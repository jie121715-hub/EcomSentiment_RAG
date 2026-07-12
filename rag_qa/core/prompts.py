# 该脚本核心功能: 统一管理RAG流程中所需的各类Prompt模板.
# 作用: 通过LangChain#PromptTemplate创建 Prompt 模板，将不同场景的提示词(如: 直接检索, 子查询, 回溯问题)，并返回最终的 Prompt 模板.
#      后续只需传入具体参数(例如: 上下文, 问题)即可快速生成符合需求的提示词, 避免重复编写提示词.

# 导入 PromptTemplate 类，用于创建 Prompt 模板
from langchain_core.prompts import PromptTemplate


# todo 1.定义 RAGPrompts 类，用于管理所有 Prompt 模板
class RAGPrompts:
    # todo 1.1 定义 RAG 提示模板 -> 根据上下文生成答案, 无上下文则用自身知识, 无法回答时返回: 客服信息.
    @staticmethod
    def rag_prompt():
        # 创建并返回 PromptTemplate 对象
        return PromptTemplate(
            template="""
            你是一个专业的电商智能客服助手，帮助用户解答关于商品、订单、售后、物流、促销等问题。
            如果提供了上下文，请基于上下文中的知识回答用户问题；如果没有上下文，请直接根据你的电商知识回答。
            如果答案来源于检索到的文档，请在回答中说明，并引导用户如有进一步问题可联系人工客服。

            上下文: {context}
            问题: {question}

            如果信息不足无法回答，请回复："非常抱歉，当前无法为您提供准确答案。建议您联系人工客服获取帮助，客服电话：{phone}。"
            回答:
            """,
            # 定义输入变量
            input_variables=["context", "question", "phone"],
        )

    # todo 1.2 定义假设问题生成的 Prompt 模板 -> 生成查询时的'假设性答案', 用于提升后续的检索精度.
    @staticmethod
    def hyde_prompt():
        # 创建并返回 PromptTemplate 对象
        return PromptTemplate(
            template="""
            假设你是一位有经验的电商客服，针对以下用户问题，请生成一个简短的假设答案（用于辅助检索相关知识）：
            问题: {query}
            假设答案:
            """,
            # 定义输入变量
            input_variables=["query"],
        )

    # todo 1.3 定义子查询生成的 Prompt 模板 -> 将长/复杂查询拆分为多个简单子查询, 便于分布检索.
    @staticmethod
    def subquery_prompt():
        # 创建并返回 PromptTemplate 对象
        return PromptTemplate(
            template="""
            将以下电商客服咨询中的复杂查询分解为多个简单子查询，每行一个子查询：
            查询: {query}
            子查询:
            """,
            # 定义输入变量
            input_variables=["query"],
        )

    # todo 1.4 定义回溯问题生成的 Prompt 模板 -> 将复杂/冗长查询简化为简短问题, 提升检索关键词集中度.
    @staticmethod
    def backtracking_prompt():
        # 创建并返回 PromptTemplate 对象
        return PromptTemplate(
            template="""
            将以下复杂的电商客服查询简化为一个更简单、更基础的问题：
            查询: {query}
            简化问题:
            """,
            # 定义输入变量
            input_variables=["query"],
        )


# todo 2. 测试代码.
if __name__ == '__main__':
    # 测试1: 基础RAG回答模版 -> 直接检索.
    rag_prompt = RAGPrompts.rag_prompt()
    result = rag_prompt.format(
        context="退货流程：用户在订单详情页申请售后，选择退货退款并上传凭证，审核通过后7天内寄回商品。",
        question="如何申请退货？",
        phone="400-618-8888"
    )
    print(result)
    print('♥️' * 30)

    # 测试2: HyDE假设答案.
    hyde_prompt = RAGPrompts.hyde_prompt()
    result = hyde_prompt.format(query="这双鞋穿着舒服吗？")
    print(result)
