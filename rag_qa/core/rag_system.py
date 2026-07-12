# 该脚本用于: RAG系统的核心逻辑 -> 实现RAG(检索增强生成)系统的核心逻辑, 整合查询分类(意图识别), 策略选择, 文档检索 和 答案生成.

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

from base.config import Config
from base.logger import logger

conf = Config()


# todo 3. 定义RAGSystem类 -> 封装RAG系统的完整流程.
class RAGSystem:
    # todo 3.1 初始化方法.
    def __init__(self, vector_store, llm):
        self.vector_store = vector_store
        self.llm = llm
        self.rag_prompt = RAGPrompts.rag_prompt()

        # 初始化查询分类器
        classifier_path = os.path.join(rag_qa_path, 'models', 'bert_query_classifier')
        self.query_classifier = QueryClassifier(classifier_path)

        # 初始化策略选择器
        self.strategy_selector = StrategySelector()

    # todo 3.2 HyDE策略: 假设文档检索.
    def _retrieve_with_hyde(self, query, source_filter=None):
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query[:30]}')")
        hyde_prompt_template = RAGPrompts.hyde_prompt()
        try:
            hypo_answer = self.llm(hyde_prompt_template.format(query=query)).strip()
            logger.info(f"HyDE 生成的假设答案: '{hypo_answer[:50]}'")
            return self.vector_store.hybrid_search_with_rerank(
                hypo_answer,
                k=conf.RETRIEVAL_K,
                source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"HyDE 策略执行失败: {e}")
            return []

    # todo 3.3 子查询策略: 拆分为子查询分别检索后合并.
    def _retrieve_with_subqueries(self, query, source_filter=None):
        logger.info(f"使用子查询策略进行检索 (查询: '{query[:30]}')")
        subquery_prompt_template = RAGPrompts.subquery_prompt()
        try:
            subqueries_text = self.llm(subquery_prompt_template.format(query=query)).strip()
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

    # todo 3.4 回溯问题策略: 将复杂查询简化为基础问题后再检索.
    def _retrieve_with_backtracking(self, query, source_filter=None):
        logger.info(f"使用回溯问题策略进行检索 (查询: '{query[:30]}')")
        backtrack_prompt_template = RAGPrompts.backtracking_prompt()
        try:
            simplified_query = self.llm(backtrack_prompt_template.format(query=query)).strip()
            logger.info(f"生成的回溯问题: '{simplified_query[:50]}'")
            return self.vector_store.hybrid_search_with_rerank(
                simplified_query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"回溯问题策略执行失败: {e}")
            return []

    # todo 3.5 核心方法: 根据检索策略检索文档, 筛选最终上下文.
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

    # todo 3.6 RAG系统对外核心接口 -> 完整问答流程.
    def generate_answer(self, query, source_filter=None):
        start_time = time.time()
        logger.info(f"开始处理查询: {query}, 类别过滤: {source_filter}")

        # 查询分类 -> 意图识别
        query_category = self.query_classifier.predict_category(query)

        # 产品咨询 -> 直接调用LLM生成答案 (可结合常识)
        if query_category == "产品咨询":
            logger.info("查询为产品咨询, 直接调用LLM生成答案")
            prompt_input = self.rag_prompt.format(
                context="",
                question=query,
                phone=conf.CUSTOMER_SERVICE_PHONE
            )
            try:
                answer = self.llm(prompt_input)
            except Exception as e:
                logger.error(f'直接调用LLM失败: {e}')
                answer = f"抱歉,处理您的产品咨询时出错,请联系人工客服: {conf.CUSTOMER_SERVICE_PHONE}"

            processing_time = time.time() - start_time
            logger.info(f"产品咨询处理完成, 耗时: {processing_time:.3f}s")
            return answer

        # 售后问题 -> 执行完整RAG流程
        logger.info("查询为售后问题, 执行完整 RAG 流程")

        strategy = self.strategy_selector.select_strategy(query)
        context_docs = self.retrieve_and_merge(query, source_filter=source_filter, strategy=strategy)

        if context_docs:
            context = "\n\n".join([doc.page_content for doc in context_docs])
            logger.info(f"构建上下文完成, 包含 {len(context_docs)} 个文档块")
        else:
            context = ""
            logger.info("未检索到相关文档, 上下文为空")

        prompt_input = self.rag_prompt.format(
            context=context,
            question=query,
            phone=conf.CUSTOMER_SERVICE_PHONE
        )

        try:
            answer = self.llm(prompt_input)
        except Exception as e:
            logger.error(f'RAG流程LLM调用失败: {e}')
            answer = f"抱歉,处理您的售后问题时出错,请联系人工客服: {conf.CUSTOMER_SERVICE_PHONE}"

        processing_time = time.time() - start_time
        logger.info(f"售后问题处理完成, 耗时: {processing_time:.3f}s")
        return answer


# todo 4.测试代码.
if __name__ == '__main__':
    vector_store = VectorStore()
    llm = StrategySelector().call_dashscope
    rag_system = RAGSystem(vector_store, llm)
    answer = rag_system.generate_answer('如何申请退货退款', source_filter='after_sales')
    print(answer)
