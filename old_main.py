# 该脚本用于: 完成EcomRAG项目的整体流程, 即: 接收用户问题 -> BM25算阈值 -> 决定执行MySQL FQA 还是 Milvus RAG -> 获取答案 -> 返回给用户

import warnings
warnings.filterwarnings("ignore")

# todo 1. 导包.
# 导入 MySQL 系统组件，用于数据库操作和搜索
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.retrieval.bm25_search import BM25Search
# 导入 RAG 系统组件，用于知识库检索和答案生成
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
# 导入配置和日志工具，用于系统配置和日志记录
from base.config import config
from base.logger import logger
# 导入 OpenAI 客户端，用于调用 DashScope API
from openai import OpenAI
# 导入时间库，用于记录处理时间
import time


# todo 2. 集成问答系统的核心类.
# 该类的作用: 集成问答系统的核心功能(主类), 把各种工具拼起来干活.
# 先查MySQL中的现成答案(BM25关键词匹配) -> 靠谱就用 -> 不靠谱就用RAG重新生成 -> 啥都没有就说 没找到.
class IntegratedQASystem:
    # todo 2.1 初始化方法 -> 创建系统需要的各种工具.
    def __init__(self):
        # 1. 初始化日志工具和配置对象.
        self.logger = logger
        self.config = config

        # 2. 初始化 MySQL 客户端 和 Redis客户端(缓存), BM25 搜索模块（第一级：FAQ快速匹配）
        self.mysql_client = MySQLClient()
        self.redis_client = RedisClient()
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)

        # 3. 初始化大语言模型 -> LLM客户端.
        try:
            self.client = OpenAI(api_key=self.config.DASHSCOPE_API_KEY, base_url=self.config.DASHSCOPE_BASE_URL)
        except Exception as e:
            self.logger.error(f"OpenAI 客户端初始化失败: {e}")
            raise

        # 4. 初始化向量数据库 + RAG系统（第二级：深度语义检索）
        self.vector_store = VectorStore()
        self.rag_system = RAGSystem(self.vector_store, self.call_dashscope)

    # todo 2.2 调用大语言模型的方法: 给RAG系统用的.
    def call_dashscope(self, prompt):
        """
        函数作用: 调用DashScope的大模型生成文本 -> 例如: 答案, 子问题.
        :param prompt: 输入给模型的提示文本(字符串)
        :return: 模型生成的文本, 如果调用失败, 就返回错误提示.
        """
        try:
            completion = self.client.chat.completions.create(
                model=self.config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业的电商智能客服助手, 请基于上下文信息认真回答问题。"},
                    {"role": "user", "content": prompt},
                ]
            )
            return completion.choices[0].message.content if completion.choices else "错误：无效的 LLM 响应"
        except Exception as e:
            self.logger.error(f"LLM 调用失败: {e}")
            return f"错误：LLM 调用失败 - {e}"

    # todo 2.3 处理查询的核心方法 -> 两级回退架构.
    def query(self, query, source_filter=None):
        """
        函数功能: 处理用户的问题, 先查MySQL FAQ(BM25) -> 不靠谱则RAG(Milvus + LLM) -> 返回答案.
        :param query: 用户问的问题, 例如: 如何退货?
        :param source_filter: 来源过滤条件(商品/订单/售后/促销/物流)
        :return: 最终的答案.
        """
        # 1. 记录开始时间
        start_time = time.time()
        self.logger.info(f'开始处理问题: {query}, 来源过滤条件: {source_filter or "不限"}')

        # 2. 【第一级】调用BM25查MySQL FAQ中的现成答案
        answer, need_rag = self.bm25_search.search(query, threshold=0.85)

        # 3. 根据BM25结果分流处理
        if answer:
            # 情况1: FAQ中找到了靠谱答案, 直接返回
            self.logger.info(f"BM25找到了靠谱答案: {answer[:50]}...")
            processing_time = time.time() - start_time
            self.logger.info(f"处理完成, 用时: {processing_time:.3f}秒")
            return answer
        elif need_rag:
            # 情况2: FAQ答案不靠谱/相关度不够, 触发【第二级】RAG深度检索
            self.logger.info(f"BM25答案不满足阈值, 触发RAG系统深度检索...")
            answer = self.rag_system.generate_answer(query, source_filter=source_filter)
            self.logger.info(f"RAG系统生成了答案: {answer[:50]}...")
            processing_time = time.time() - start_time
            self.logger.info(f"处理完成, 用时: {processing_time:.3f}秒")
            return answer
        else:
            # 情况3: FAQ中完全没找到相关答案
            self.logger.info(f'BM25未找到任何相关答案.')
            processing_time = time.time() - start_time
            self.logger.info(f"处理完成, 用时: {processing_time:.3f}秒")
            return '抱歉，没有找到和您问题相关的答案，建议您联系人工客服（电话：{}）获取帮助！'.format(
                self.config.CUSTOMER_SERVICE_PHONE)


# todo 3. 主函数 -> 给用户用的交互式界面.
def main():
    """
    函数功能: 系统的入口, 用户可以在这里输入问题, 选择类别过滤, 然后看答案.
    """
    # 1. 初始化集成QA系统
    print("正在初始化电商智能客服系统，请稍候...")
    qa_system = IntegratedQASystem()
    qa_system.logger.info('电商智能客服系统初始化完成!')

    try:
        # 2. 打印欢迎信息
        print('\n' + '=' * 65)
        print('           EcomRAG — 电商智能客服问答系统')
        print('=' * 65)
        print(f'支持的业务类别: {qa_system.config.VALID_SOURCES}')
        print(f'人工客服电话: {qa_system.config.CUSTOMER_SERVICE_PHONE}')
        print("用法: 输入问题按回车查看答案, 输入 'exit' 退出系统。")
        print('=' * 65)

        # 3. 循环等待用户录入问题
        while True:
            query = input('\n请录入您的问题: ').strip()
            if query.lower() == 'exit':
                qa_system.logger.info('用户输入了exit, 准备退出系统...')
                print('感谢使用EcomRAG电商智能客服，祝您购物愉快！')
                break

            # 选择业务类别过滤
            source_filter = input(
                f'请选择业务类别 ({"/".join(qa_system.config.VALID_SOURCES)}), 直接回车不过滤: '
            ).strip()

            if source_filter:
                if source_filter not in qa_system.config.VALID_SOURCES:
                    qa_system.logger.warning(f'用户输入了无效的类别: {source_filter}')
                    source_filter = None
                else:
                    qa_system.logger.info(f'用户选择了类别过滤: {source_filter}')

            # 调用查询方法，获取答案
            answer = qa_system.query(query, source_filter=source_filter)
            print(f'\n📝 答案: {answer}')
            print('-' * 65)

    except KeyboardInterrupt:
        print('\n\n系统被用户中断。')
    except Exception as e:
        qa_system.logger.error(f"系统处理异常: {e}")
        print(f'系统出现错误: {e}，请联系管理员。客服电话: {qa_system.config.CUSTOMER_SERVICE_PHONE}')
    finally:
        # 清理资源
        qa_system.mysql_client.close()
        qa_system.logger.info('MySQL连接关闭, 系统退出.')


# todo 4. 程序的主入口.
if __name__ == '__main__':
    main()
