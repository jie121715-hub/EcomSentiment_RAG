# 该脚本用于: Redis缓存客户端 -> 缓存BM25检索结果, 加速常见问题的响应.

# 导包
import redis
import json
import os
import sys

# 路径配置
current_dir = os.path.dirname(os.path.abspath(__file__))
mysql_qa_path = os.path.dirname(os.path.dirname(current_dir))
project_root = os.path.dirname(mysql_qa_path)
sys.path.insert(0, project_root)

from base.config import Config
from base.logger import logger

conf = Config()


class RedisClient:
    """Redis缓存客户端, 用于缓存FAQ检索结果."""

    def __init__(self):
        self.host = conf.REDIS_HOST
        self.port = conf.REDIS_PORT
        self.password = conf.REDIS_PASSWORD
        self.db = conf.REDIS_DB
        self.client = None
        self._connect()

    def _connect(self):
        """连接Redis服务器."""
        try:
            self.client = redis.Redis(
                host=self.host,
                port=self.port,
                password=self.password,
                db=self.db,
                decode_responses=True
            )
            self.client.ping()
            logger.info(f"Redis连接成功: {self.host}:{self.port}")
        except Exception as e:
            logger.warning(f"Redis连接失败(将不使用缓存): {e}")
            self.client = None

    def set_data(self, key, value, ex=3600):
        """设置缓存数据.

        :param key: 缓存键
        :param value: 缓存值(自动JSON序列化)
        :param ex: 过期时间(秒), 默认1小时
        """
        if self.client:
            try:
                self.client.set(key, json.dumps(value, ensure_ascii=False), ex=ex)
            except Exception as e:
                logger.warning(f"Redis写入失败: {e}")

    def get_data(self, key):
        """获取缓存数据.

        :param key: 缓存键
        :return: 缓存值(自动JSON反序列化), 不存在返回None
        """
        if self.client:
            try:
                data = self.client.get(key)
                return json.loads(data) if data else None
            except Exception as e:
                logger.warning(f"Redis读取失败: {e}")
        return None

    def get_answer(self, query):
        """获取缓存的问答结果（模板标准：直接返回Redis中的答案字符串）.

        :param query: 用户查询文本
        :return: 缓存的答案, 不存在返回None
        """
        try:
            answer = self.client.get(f"answer:{query}")
            if answer:
                logger.info(f'从Redis中获取答案成功: {query[:30]}')
                return answer
            return None
        except Exception as e:
            logger.warning(f"Redis读取答案失败: {e}")
            return None

    def set_answer(self, query, answer):
        """缓存问答结果.

        :param query: 用户查询文本
        :param answer: 系统返回的答案
        """
        self.set_data(f"answer:{query}", answer)


if __name__ == '__main__':
    rc = RedisClient()
    rc.set_answer("如何退货", "您可以在订单详情页申请退货，审核通过后7天内寄回商品即可。")
    result = rc.get_answer("如何退货")
    print(f"缓存结果: {result}")
