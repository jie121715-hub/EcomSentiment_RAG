# 该脚本用于: BM25搜索, 阈值: >= 0.85才会走MySQL系统.
# 流程: Redis缓存 → BM25评分 → MySQL获取答案 → 缓存到Redis → 不满足阈值则走RAG

# 导包
from rank_bm25 import BM25Okapi                 # 导入 BM25 算法
import numpy as np                              # 导入数值计算库
import os
import sys

# 路径配置
current_dir = os.path.dirname(os.path.abspath(__file__))
mysql_qa_path = os.path.dirname(os.path.dirname(current_dir))
project_root = os.path.dirname(mysql_qa_path)
sys.path.insert(0, project_root)

from mysql_qa.utils.preprocess import preprocess_text    # 导入文本预处理
from base.logger import logger


# todo 1. 定义BM25搜索类 -> 封装数据加载, 模型初始化, 相似度计算, 答案检索等...
class BM25Search:
    # todo 1.1 初始化函数 -> 客户端实例, 模型参数, 加载数据.
    def __init__(self, redis_client, mysql_client):
        # 1. 日志实例.
        self.logger = logger
        # 2. Redis客户端实例.
        self.redis_client = redis_client
        # 3. MySQL客户端实例.
        self.mysql_client = mysql_client
        # 4. 初始化BM25模型.
        self.bm25 = None
        # 5. 初始化分词后的问题列表.
        self.questions = None
        # 6. 初始化原始问题列表.
        self.original_questions = None
        # 7. 调用数据加载方法 -> 优先从Redis缓存加载问题, 缓存未命中则从MySQL加载并缓存到Redis.
        self._load_data()

    # todo 1.2 数据加载方法 -> 优先从Redis缓存加载, 缓存未命中则从MySQL加载.
    def _load_data(self):
        # 1. 定义Redis缓存键 -> 区分原始问题 和 分词后问题的缓存.
        original_key = "qa_original_questions"      # 原始问题缓存键
        tokenized_key = "qa_tokenized_questions"    # 分词后问题缓存键

        # 2. 从Redis中获取原始问题 -> 缓存读取速度快, 减少数据库访问.
        self.original_questions = self.redis_client.get_data(original_key)

        # 3. 从Redis中获取分词后的问题.
        tokenized_questions = self.redis_client.get_data(tokenized_key)

        # 4. 若Redis缓存中无数据(或者数据不完整) -> 则从MySQL加载并更新缓存.
        if not self.original_questions or not tokenized_questions:
            # 4.1 从MySQL获取原始问题列表, 格式为 元组嵌套, 例如: (('问题1',), ('问题2',)...)
            rows = self.mysql_client.fetch_questions()

            # 4.2 若MySQL也无问题数据, 记录警告日志并返回.
            if not rows:
                self.logger.warning('未从MySQL加载到任何问题数据')
                return

            # 4.3 提取为纯字符串列表（统一格式）
            self.original_questions = [q[0] for q in rows]

            # 4.4 对原始问题进行分词处理 -> 转换为词语列表.
            tokenized_questions = [preprocess_text(q) for q in self.original_questions]

            # 4.5 缓存到Redis中（下次启动直接从Redis加载，不再查MySQL）
            self.redis_client.set_data(original_key, self.original_questions)
            self.redis_client.set_data(tokenized_key, tokenized_questions)
            self.logger.info(f'从MySQL加载并缓存了 {len(self.original_questions)} 条FAQ到Redis')

        # 5. 保存分词后的问题列表 -> 用于BM25模型初始化.
        self.questions = tokenized_questions
        # 6. 初始化BM25模型.
        self.bm25 = BM25Okapi(self.questions)
        # 7. 记录INFO日志
        self.logger.info(f'BM25模型初始化成功, 共 {len(self.questions)} 条FAQ')

    # todo 1.3 softmax分数归一化方法 -> 将BM25分数转换为概率分布, 便于阈值判断.
    def _softmax(self, scores):
        # 对输入分数进行softmax归一化, 输出总和为1的概率分布.
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / np.sum(exp_scores)

    # todo 1.4 核心搜索方法: 处理查询, 计算相似度, 返回匹配答案 或 提示无结果.
    def search(self, query, threshold=0.85):
        """
        根据输入查询检索最相似的问题并返回对应答案.
        流程: Redis缓存 → BM25评分 → MySQL获取答案 → 缓存到Redis → 返回

        :param query: 用户查询文本
        :param threshold: 相似度阈值 -> 超过此值即为匹配成功
        :return: 匹配成功: (答案, False), 未匹配: (None, True)
                 False:命中缓存/找到答案, True:需要走RAG
        """
        # 1. 检查查询有效性 -> 空或者非字符串类型认为无效.
        if not query or not isinstance(query, str):
            self.logger.error('无效查询: 查询为空或者非字符串类型')
            return None, True

        # 2. 先检查Redis缓存 -> 缓存命中则直接返回（不走BM25计算）.
        cached_answer = self.redis_client.get_answer(query)
        if cached_answer:
            self.logger.info(f"Redis缓存命中: {query[:30]}")
            return cached_answer, False     # False: 命中缓存, 无需RAG

        # 3. 走到这里, 说明: 缓存未命中, 需要BM25检索.
        if self.bm25 is None or len(self.questions) == 0:
            self.logger.warning("BM25索引为空, 直接触发RAG")
            return None, True

        try:
            # 4. 对查询文本进行分词预处理.
            query_tokens = preprocess_text(query)
            # 5. 计算查询与所有问题的BM25相似度.
            scores = self.bm25.get_scores(query_tokens)
            if len(scores) == 0:
                return None, True

            # 6. 对分数进行softmax归一化 -> 转换为概率分布.
            softmax_score = self._softmax(scores)
            # 7. 找到最高相似度对应的索引和分数.
            best_idx = softmax_score.argmax()
            best_score = softmax_score[best_idx]
            self.logger.info(f'BM25最佳匹配索引: {best_idx}, 得分: {best_score:.4f}')

            # 8. 若最高分超过阈值, 视为匹配成功.
            if best_score >= threshold:
                # 8.1 获取最高匹配度的原始问题 -> 用于从数据库查询答案.
                original_question = self.original_questions[best_idx]
                # 8.2 从MySQL数据库中查询该问题的答案.
                answer = self.mysql_client.fetch_answer(original_question)
                if answer:
                    # 8.3 将 查询-答案对 缓存到Redis中 -> 供下次查询用.
                    self.redis_client.set_data(f'answer:{query}', answer)
                    # 8.4 记录INFO级别日志: 搜索成功及相似度.
                    self.logger.info(f'搜索成功, 相似度: {best_score:.3f}')
                    return answer, False     # False: 找到答案, 无需RAG

            # 9. 若未超过阈值, 记录INFO级日志并返回, 触发RAG回退.
            self.logger.info(f'未找到可靠答案, 最高匹配度: {best_score:.3f}(低于阈值{threshold})')
            return None, True               # True: 需要走RAG

        except Exception as e:
            self.logger.error(f'BM25检索异常: {e}')
            return None, True


# todo 2. 测试代码.
if __name__ == '__main__':
    from mysql_qa.cache.redis_client import RedisClient
    from mysql_qa.db.mysql_client import MySQLClient

    # 1. 实例化Redis 和 MySQL客户端.
    redis_client = RedisClient()
    mysql_client = MySQLClient()

    # 2. 创建BM25搜索实例.
    bm25_search = BM25Search(redis_client, mysql_client)

    # 3. 测试搜索功能.
    result = bm25_search.search(query='如何退货')
    print(f'result: {result}')

    mysql_client.close()
