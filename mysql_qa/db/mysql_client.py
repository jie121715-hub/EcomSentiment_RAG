# 该脚本用于: MySQL数据库客户端 -> 连接管理、建表、数据导入、查询.

# 导包
import pymysql
import csv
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


class MySQLClient:
    """MySQL数据库客户端, 负责电商FAQ数据的存储和查询."""

    def __init__(self):
        self.host = conf.MYSQL_HOST
        self.user = conf.MYSQL_USER
        self.password = conf.MYSQL_PASSWORD
        self.database = conf.MYSQL_DATABASE
        self.connection = None
        self._connect()
        self._create_table()
        self.cursor = self.connection.cursor() if self.connection else None
        if not self.cursor:
            logger.error("MySQL游标创建失败：连接不可用")

    def _connect(self):
        """建立MySQL数据库连接."""
        try:
            self.connection = pymysql.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                database=self.database,
                charset='utf8mb4'
            )
            logger.info(f"MySQL连接成功: {self.host}/{self.database}")
        except Exception as e:
            logger.error(f"MySQL连接失败: {e}")
            # 尝试创建数据库
            try:
                conn = pymysql.connect(
                    host=self.host,
                    user=self.user,
                    password=self.password,
                    charset='utf8mb4'
                )
                with conn.cursor() as cursor:
                    cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.database} CHARACTER SET utf8mb4")
                conn.close()
                self.connection = pymysql.connect(
                    host=self.host,
                    user=self.user,
                    password=self.password,
                    database=self.database,
                    charset='utf8mb4'
                )
                logger.info(f"数据库 {self.database} 创建成功并连接")
            except Exception as e2:
                logger.error(f"创建数据库失败: {e2}")

    def _create_table(self):
        """创建电商FAQ数据表."""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS ecom_faq (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        category VARCHAR(100) COMMENT '问题类别(产品咨询/订单问题/售后服务/促销活动/物流配送)',
                        question TEXT COMMENT '常见问题',
                        answer TEXT COMMENT '标准答案'
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """)
            self.connection.commit()
            logger.info("电商FAQ数据表 ecom_faq 已就绪")
        except Exception as e:
            logger.error(f"创建表失败: {e}")

    def insert_from_csv(self, csv_path):
        """从CSV文件批量导入FAQ数据.

        CSV格式: category, question, answer
        """
        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader)  # 跳过表头
                with self.connection.cursor() as cursor:
                    for row in reader:
                        if len(row) >= 3:
                            cursor.execute(
                                "INSERT INTO ecom_faq (category, question, answer) VALUES (%s, %s, %s)",
                                (row[0].strip(), row[1].strip(), row[2].strip())
                            )
                self.connection.commit()
                logger.info(f"CSV数据导入成功: {csv_path}")
        except Exception as e:
            logger.error(f"CSV导入失败: {e}")

    def fetch_questions(self):
        """获取所有FAQ问题列表, 用于BM25构建索引（模板标准方法名）."""
        try:
            self.cursor.execute("SELECT question FROM ecom_faq")
            return self.cursor.fetchall()
        except Exception as e:
            logger.error(f"获取问题列表失败: {e}")
            return []

    def fetch_answer(self, question):
        """根据问题文本获取标准答案（模板标准方法名）."""
        try:
            self.cursor.execute("SELECT answer FROM ecom_faq WHERE question = %s", (question,))
            result = self.cursor.fetchone()
            return result[0] if result else None
        except Exception as e:
            logger.error(f"查询答案失败: {e}")
            return None

    def get_all_questions(self):
        """获取所有FAQ问题列表（兼容旧方法名）."""
        return self.fetch_questions()

    def get_answer_by_question(self, question):
        """根据问题文本获取标准答案（兼容旧方法名）."""
        return self.fetch_answer(question)

    def close(self):
        """关闭数据库连接."""
        if self.cursor:
            self.cursor.close()
        if self.connection:
            self.connection.close()
            logger.info("MySQL连接已关闭")


if __name__ == '__main__':
    client = MySQLClient()
    client.insert_from_csv("../data/电商FAQ问答.csv")
    questions = client.get_all_questions()
    print(f"FAQ问题总数: {len(questions)}")
    if questions:
        print(f"示例: {questions[0]}")
    client.close()
