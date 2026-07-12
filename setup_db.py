# 该脚本用于: 一键完成 MySQL建库建表 + Milvus建库（运行一次即可）
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pymilvus import MilvusClient
from base.config import config as conf
from base.logger import logger

# 1. 创建 Milvus 数据库
milvus_client = MilvusClient(uri=f"http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}")
try:
    milvus_client.create_database(conf.MILVUS_DATABASE_NAME)
    logger.info(f"Milvus数据库 '{conf.MILVUS_DATABASE_NAME}' 创建成功")
except Exception as e:
    if "already exist" in str(e).lower():
        logger.info(f"Milvus数据库 '{conf.MILVUS_DATABASE_NAME}' 已存在，跳过")
    else:
        logger.error(f"创建Milvus数据库失败: {e}")
        raise

# 2. MySQL 建库建表
from mysql_qa.db.mysql_client import MySQLClient
mysql_client = MySQLClient()
logger.info("MySQL表检查完毕")
mysql_client.close()

print("\n✅ 初始化完成！现在可以运行 setup_milvus.py 了")
