# 该脚本是: MySQL_QA系统的主入口 -> 独立运行BM25+MySQL+Redis的FAQ问答.

import os
import sys

# 路径配置
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.retrieval.bm25_search import BM25Search
from base.config import config
from base.logger import logger


class MySQLQASystem:
    """独立的MySQL FAQ问答系统."""

    def __init__(self):
        self.mysql_client = MySQLClient()
        self.redis_client = RedisClient()
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)
        logger.info("MySQL FAQ问答系统初始化完成")

    def query(self, question, threshold=0.85):
        """
        :param question: 用户问题
        :param threshold: BM25分数阈值
        :return: (answer, need_rag) 元组
        """
        return self.bm25_search.search(question, threshold=threshold)

    def close(self):
        self.mysql_client.close()


if __name__ == '__main__':
    qa = MySQLQASystem()
    while True:
        q = input("\n请输入您的问题 (exit退出): ").strip()
        if q.lower() == 'exit':
            break
        answer, need_rag = qa.query(q)
        if answer:
            print(f"答案: {answer}")
        elif need_rag:
            print("FAQ未找到满意答案, 建议使用RAG系统检索.")
        else:
            print("未找到相关答案.")
    qa.close()
