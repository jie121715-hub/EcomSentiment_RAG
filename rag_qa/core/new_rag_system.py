# 该脚本用于: RAG系统v2.0核心逻辑 -> 在v1.0基础上新增多轮对话支持(history参数)和流式输出(Generator)
# 核心流程: BERT意图分类 → 产品咨询直接LLM / 售后问题→策略选择→多策略检索→结合对话历史生成流式答案

# todo 1.导包
import sys, os
import time

from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.query_classifier import QueryClassifier
from rag_qa.core.strategy_selector import StrategySelector
from rag_qa.core.vector_store import VectorStore

# todo 2.配置项目路径.
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, rag_qa_path)
sys.path.insert(0, project_root)

from base.config import config as conf
from base.logger import logger


# todo 3. 定义RAGSystem类 -> 封装RAG系统v2.0的完整流程（多轮对话 + 流式输出）.
class RAGSystem:
    # todo 3.1 初始化方法.
    def __init__(self, vector_store, llm, openai_client=None):
        """
        :param vector_store: Milvus向量存储实例
        :param llm: LLM调用函数（v2.0为流式Generator，yield token）
        :param openai_client: OpenAI客户端实例（可选，复用已有客户端避免重复创建）
        """
        self.vector_store = vector_store
        self.llm = llm  # v2.0: 这是一个Generator函数，调用后返回生成器
        self.rag_prompt = RAGPrompts.rag_prompt()

        # 初始化查询分类器
        classifier_path = os.path.join(rag_qa_path, 'models', 'bert_query_classifier')
        self.query_classifier = QueryClassifier(classifier_path)

        # 初始化策略选择器（复用传入的OpenAI客户端，避免重复创建）
        self.strategy_selector = StrategySelector(client=openai_client)

    # todo 3.2 内部工具方法: 消费流式生成器，返回完整字符串（用于策略阶段的非流式调用）.
    def _collect_stream(self, prompt):
        """
        v2.0新增: llm是流式Generator，但HyDE/子查询/回溯策略需要完整字符串。
        此方法消费生成器的所有token，拼接后返回完整文本。

        :param prompt: 输入给LLM的提示文本
        :return: 完整的LLM响应字符串
        """
        try:
            result = self.llm(prompt)
            # 如果返回的是字符串（错误情况），直接返回
            if isinstance(result, str):
                return result
            # 否则消费生成器，收集所有token
            collected = ""
            for token in result:
                if token:
                    collected += token
            return collected if collected else "直接检索"
        except Exception as e:
            logger.error(f"收集流式响应失败: {e}")
            return "直接检索"

    # todo 3.3 HyDE策略: 假设文档检索（内部消费流式LLM）.
    def _retrieve_with_hyde(self, query, source_filter=None):
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query[:30]}')")
        hyde_prompt_template = RAGPrompts.hyde_prompt()
        try:
            # v2.0: 使用_collect_stream消费流式LLM获取完整假设答案
            hypo_answer = self._collect_stream(
                hyde_prompt_template.format(query=query)
            ).strip()
            logger.info(f"HyDE 生成的假设答案: '{hypo_answer[:50]}'")
            return self.vector_store.hybrid_search_with_rerank(
                hypo_answer,
                k=conf.RETRIEVAL_K,
                source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"HyDE 策略执行失败: {e}")
            return []

    # todo 3.4 子查询策略: 拆分为子查询分别检索后合并（内部消费流式LLM）.
    def _retrieve_with_subqueries(self, query, source_filter=None):
        logger.info(f"使用子查询策略进行检索 (查询: '{query[:30]}')")
        subquery_prompt_template = RAGPrompts.subquery_prompt()
        try:
            # v2.0: 使用_collect_stream消费流式LLM获取完整子查询列表
            subqueries_text = self._collect_stream(
                subquery_prompt_template.format(query=query)
            ).strip()
            subqueries = [q.strip() for q in subqueries_text.split("\n") if q.strip()]
            logger.info(f"生成的子查询: {subqueries}")
            if not subqueries:
                logger.warning("未能生成有效的子查询")
                return []

            all_docs = []
            for sub_q in subqueries:
                docs = self.vector_store.hybrid_search_with_rerank(
                    sub_q, k=conf.RETRIEVAL_K, source_filter=source_filter
                )
                all_docs.extend(docs)
                logger.info(f"子查询 '{sub_q[:20]}' 检索到 {len(docs)} 个文档")

            unique_docs_dict = {doc.page_content: doc for doc in all_docs}
            unique_docs = list(unique_docs_dict.values())
            logger.info(f"所有子查询共检索到 {len(all_docs)} 个文档, 去重后剩 {len(unique_docs)} 个")
            return unique_docs

        except Exception as e:
            logger.error(f"子查询策略执行失败: {e}")
            return []

    # todo 3.5 回溯问题策略: 将复杂查询简化为基础问题后再检索（内部消费流式LLM）.
    def _retrieve_with_backtracking(self, query, source_filter=None):
        logger.info(f"使用回溯问题策略进行检索 (查询: '{query[:30]}')")
        backtrack_prompt_template = RAGPrompts.backtracking_prompt()
        try:
            # v2.0: 使用_collect_stream消费流式LLM获取完整回溯问题
            simplified_query = self._collect_stream(
                backtrack_prompt_template.format(query=query)
            ).strip()
            logger.info(f"生成的回溯问题: '{simplified_query[:50]}'")
            return self.vector_store.hybrid_search_with_rerank(
                simplified_query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"回溯问题策略执行失败: {e}")
            return []

    # todo 3.6 核心方法: 根据检索策略检索文档, 筛选最终上下文.
    def retrieve_and_merge(self, query, source_filter=None, strategy=None):
        if not strategy:
            strategy = self.strategy_selector.select_strategy(query)

        ranked_sub_chunks = []
        if strategy == "回溯问题检索":
            ranked_sub_chunks = self._retrieve_with_backtracking(query, source_filter=source_filter)
        elif strategy == "子查询检索":
            ranked_sub_chunks = self._retrieve_with_subqueries(query, source_filter=source_filter)
        elif strategy == "假设问题检索":
            ranked_sub_chunks = self._retrieve_with_hyde(query, source_filter=source_filter)
        else:
            logger.info(f"使用直接检索策略 (查询: '{query[:30]}')")
            ranked_sub_chunks = self.vector_store.hybrid_search_with_rerank(
                query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )

        logger.info(f"策略 {strategy} 检索到 {len(ranked_sub_chunks)} 个候选文档")
        final_context_docs = ranked_sub_chunks[:conf.CANDIDATE_M]
        logger.info(f"最终选取 {len(final_context_docs)} 个文档作为上下文")
        return final_context_docs

    # todo 3.7 格式化对话历史为Prompt文本.
    def _format_history(self, history):
        """
        v2.0新增: 将对话历史列表格式化为可注入Prompt的文本。

        :param history: list[dict] = [{"question": "...", "answer": "..."}, ...]
        :return: 格式化后的历史文本，无历史时返回空字符串
        """
        if not history:
            return ""

        formatted_lines = ["## 对话历史（最近几轮对话，用于理解上下文）"]
        for idx, turn in enumerate(history, 1):
            formatted_lines.append(f"用户第{idx}轮: {turn.get('question', '')}")
            formatted_lines.append(f"客服第{idx}轮: {turn.get('answer', '')}")
        formatted_lines.append("## 当前问题")
        return "\n".join(formatted_lines)

    # todo 3.8 RAG系统对外核心接口v2.0 -> 完整问答流程（支持多轮对话 + 流式输出）.
    def generate_answer(self, query, source_filter=None, history=None):
        """
        v2.0核心方法: 处理用户查询，结合对话历史生成流式答案。

        与v1.0的关键区别:
        1. 新增 history 参数，支持多轮对话上下文
        2. 返回 Generator[yield token]，而非完整字符串
        3. 产品咨询也走流式输出

        :param query: 用户当前问题
        :param source_filter: 业务类别过滤（products/orders/after_sales/promotion/logistics）
        :param history: 对话历史列表 [{"question": "...", "answer": "..."}, ...]
        :yield: 逐token流式输出答案
        """
        start_time = time.time()
        logger.info(f"开始处理查询: {query}, 类别过滤: {source_filter}, 历史轮数: {len(history) if history else 0}")

        # 格式化对话历史
        history_text = self._format_history(history)

        # 查询分类 -> 意图识别
        query_category = self.query_classifier.predict_category(query)

        # 产品咨询 -> 直接调用LLM生成答案（流式输出，可结合对话历史和常识）
        if query_category == "产品咨询":
            logger.info("查询为产品咨询, 直接调用LLM生成流式答案")

            # 构建完整Prompt：历史 + 当前问题
            if history_text:
                full_prompt = (
                    f"{history_text}\n"
                    f"用户当前问题: {query}\n\n"
                    f"请结合对话历史和你的电商知识回答用户问题。"
                    f"如果信息不足无法回答，请回复：'非常抱歉，当前无法为您提供准确答案。"
                    f"建议您联系人工客服获取帮助，客服电话：{conf.CUSTOMER_SERVICE_PHONE}。'"
                )
            else:
                full_prompt = self.rag_prompt.format(
                    context="",
                    question=query,
                    phone=conf.CUSTOMER_SERVICE_PHONE
                )

            try:
                for token in self.llm(full_prompt):
                    if token:
                        yield token
            except Exception as e:
                logger.error(f'产品咨询LLM流式调用失败: {e}')
                yield f"抱歉，处理您的产品咨询时出错，请联系人工客服: {conf.CUSTOMER_SERVICE_PHONE}"

            processing_time = time.time() - start_time
            logger.info(f"产品咨询处理完成, 耗时: {processing_time:.3f}s")
            return

        # 售后问题 -> 执行完整RAG流程（流式输出）
        logger.info("查询为售后问题, 执行完整 RAG 流程")

        # 步骤1: LLM选择检索策略
        strategy = self.strategy_selector.select_strategy(query)

        # 步骤2: 按策略检索文档
        context_docs = self.retrieve_and_merge(query, source_filter=source_filter, strategy=strategy)

        # 步骤3: 构建检索上下文
        if context_docs:
            context = "\n\n".join([doc.page_content for doc in context_docs])
            logger.info(f"构建上下文完成, 包含 {len(context_docs)} 个文档块")
        else:
            context = ""
            logger.info("未检索到相关文档, 上下文为空")

        # 步骤4: 构建完整Prompt（历史 + 检索上下文 + 当前问题）
        if history_text:
            # 有对话历史：将历史、检索上下文、当前问题组合
            full_prompt = (
                f"{history_text}\n"
                f"用户当前问题: {query}\n\n"
                f"检索到的相关知识:\n{context}\n\n"
                f"请基于以上对话历史、检索知识和你的电商知识回答用户当前问题。"
                f"如果信息不足无法回答，请回复：'非常抱歉，当前无法为您提供准确答案。"
                f"建议您联系人工客服获取帮助，客服电话：{conf.CUSTOMER_SERVICE_PHONE}。'\n"
                f"回答:"
            )
        else:
            # 无对话历史：使用标准RAG Prompt模板
            full_prompt = self.rag_prompt.format(
                context=context,
                question=query,
                phone=conf.CUSTOMER_SERVICE_PHONE
            )

        # 步骤5: 流式生成答案
        try:
            for token in self.llm(full_prompt):
                if token:
                    yield token
        except Exception as e:
            logger.error(f'RAG流程LLM流式调用失败: {e}')
            yield f"抱歉，处理您的售后问题时出错，请联系人工客服: {conf.CUSTOMER_SERVICE_PHONE}"

        processing_time = time.time() - start_time
        logger.info(f"售后问题处理完成, 耗时: {processing_time:.3f}s")


# todo 4.测试代码.
if __name__ == '__main__':
    # 测试1: 基础流式问答（无历史）
    print("=" * 50)
    print("测试1: 单轮流式问答")
    print("=" * 50)

    vector_store = VectorStore()

    # 模拟流式LLM（非流式包装为生成器）
    def mock_stream_llm(prompt):
        """模拟流式LLM：使用StrategySelector的非流式API包装为生成器"""
        client = StrategySelector()
        response = client.call_dashscope(prompt)
        # 逐字符yield模拟流式效果
        for char in response:
            yield char

    rag_system = RAGSystem(vector_store, mock_stream_llm)

    print("\n查询: 如何申请退货退款")
    print("答案: ", end="", flush=True)
    for token in rag_system.generate_answer('如何申请退货退款', source_filter='after_sales'):
        print(token, end="", flush=True)
    print("\n")

    # 测试2: 多轮对话流式问答
    print("=" * 50)
    print("测试2: 多轮对话流式问答")
    print("=" * 50)

    history = [
        {"question": "我买的鞋子开胶了怎么办", "answer": "根据售后政策，鞋子开胶属于质量问题。您可以在订单详情页申请售后，选择'质量问题退货'，上传鞋子开胶部位的清晰照片，审核通过后7天内寄回商品即可。"}
    ]

    print("\n对话历史:")
    for h in history:
        print(f"  用户: {h['question']}")
        print(f"  客服: {h['answer']}")
    print(f"\n当前查询: 那运费谁出？")
    print("答案: ", end="", flush=True)
    for token in rag_system.generate_answer('那运费谁出？', source_filter='after_sales', history=history):
        print(token, end="", flush=True)
    print("\n")
