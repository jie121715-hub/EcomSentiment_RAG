# 该脚本用于: 检索策略选择器 -> 根据电商用户查询选择最合适的检索增强策略.

# 导入 LangChain 提示模板
from langchain_core.prompts import PromptTemplate
# 导入日志和配置
from base.config import config
from base.logger import logger
# 导入 OpenAI
from openai import OpenAI


# todo 1. 定义StrategySelector类: 用于根据用户查询选择最合适的检索增强策略.
class StrategySelector:
    # todo 1.1 初始化方法 -> 创建大模型客户端, 加载策略选择的提示模板.
    def __init__(self, client=None):
        # 初始化 OpenAI 客户端（优先复用外部传入的客户端，避免重复创建）
        self.client = client or OpenAI(api_key=config.DASHSCOPE_API_KEY,
                                        base_url=config.DASHSCOPE_BASE_URL)
        # 获取策略选择提示模板
        self.strategy_prompt_template = self._get_strategy_prompt()

    # todo 1.2 调用大模型的API.
    def call_dashscope(self, prompt):
        try:
            completion = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手，能够根据用户输入的Prompt严格执行并返回可靠的结果"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1
            )
            return completion.choices[0].message.content if completion.choices else "直接检索"
        except Exception as e:
            logger.error(f"DashScope API 调用失败: {e}")
            return "直接检索"

    # todo 1.3 获取策略选择提示模板.
    def _get_strategy_prompt(self):
        return PromptTemplate(
            template="""
            你是一个智能助手，负责分析电商用户的查询 {query}，并从以下四种检索增强策略中选择一个最适合的策略，直接返回策略名称，不需要解释过程。

            以下是几种检索增强策略及其适用场景：

            1.  **直接检索：**
                * 描述：对用户查询直接进行检索，不进行任何增强处理。
                * 适用场景：适用于查询意图明确，需要从知识库中检索**特定信息**的问题，例如：
                    * 示例：
                        * 查询：这件商品支持7天无理由退货吗？
                        * 策略：直接检索
                    * 查询：优惠券如何使用？
                        * 策略：直接检索

            2.  **假设问题检索（HyDE）：**
                * 描述：使用 LLM 生成一个假设的答案，然后基于假设答案进行检索。
                * 适用场景：适用于查询较为抽象，直接检索效果不佳的问题，例如：
                    * 示例：
                        * 查询：这件衣服适合什么季节穿？
                        * 策略：假设问题检索

            3.  **子查询检索：**
                * 描述：将复杂的用户查询拆分为多个简单的子查询，分别检索并合并结果。
                * 适用场景：适用于查询涉及多个方面，需要分别检索不同信息的问题，例如：
                    * 示例：
                        * 查询：对比华为和小米最新款手机的拍照和续航能力
                        * 策略：子查询检索

            4.  **回溯问题检索：**
                * 描述：将复杂的用户查询转化为更基础、更易于检索的问题，然后进行检索。
                * 适用场景：适用于查询较为复杂，需要简化后才能有效检索的问题，例如：
                    * 示例：
                        * 查询：我上个月买的手机现在屏幕出现了一条绿线这是不是质量问题能不能免费维修
                        * 策略：回溯问题检索

            根据用户查询 {query}，直接返回最适合的策略名称，例如 "直接检索"。不要输出任何分析过程或其他内容。
            """
            ,
            input_variables=["query"],
        )

    # todo 1.4 选择检索策略.
    def select_strategy(self, query):
        strategy = self.call_dashscope(self.strategy_prompt_template.format(query=query)).strip()
        logger.info(f"为查询 '{query[:30]}' 选择的检索策略：{strategy}")
        return strategy


if __name__ == '__main__':
    ss = StrategySelector()
    ss.select_strategy('这件衣服的面料成分是什么')
    ss.select_strategy('对比一下店里两款蓝牙耳机的降噪效果和续航时间')
    ss.select_strategy('我前几天买的鞋子开胶了这是不是质量问题怎么处理')
