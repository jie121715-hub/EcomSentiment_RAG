# 该脚本用于: 一键将文档向量化并存入Milvus（无需命令行参数）
import os
import sys

# 确保项目根目录在路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from base.config import config as conf
from base.logger import logger
from rag_qa.core.document_processor import process_documents
from rag_qa.core.vector_store import VectorStore


def main():
    logger.info("=" * 50)
    logger.info("开始文档向量化处理...")
    logger.info("=" * 50)

    # 初始化向量库
    vector_store = VectorStore(
        collection_name=conf.MILVUS_COLLECTION_NAME,
        host=conf.MILVUS_HOST,
        port=conf.MILVUS_PORT,
        database=conf.MILVUS_DATABASE_NAME,
    )

    total_chunks = 0
    for source_dir in conf.VALID_SOURCES:
        dir_path = os.path.join(conf.DATA_DIR, 'ecom_data', f"{source_dir}_data")
        if os.path.exists(dir_path):
            logger.info(f"处理目录: {dir_path}")
            try:
                chunks = process_documents(
                    dir_path,
                    conf.PARENT_CHUNK_SIZE,
                    conf.CHILD_CHUNK_SIZE,
                    conf.CHUNK_OVERLAP,
                )
                if chunks:
                    vector_store.add_documents(chunks)
                    total_chunks += len(chunks)
                    logger.info(f"  -> 添加了 {len(chunks)} 个文档块")
                else:
                    logger.info(f"  -> 未发现有效文档")
            except Exception as e:
                logger.error(f"处理 {dir_path} 出错: {e}")
        else:
            logger.warning(f"目录不存在，跳过: {dir_path}")

    logger.info("=" * 50)
    logger.info(f"全部完成！共入库 {total_chunks} 个文档块")
    logger.info("=" * 50)


if __name__ == '__main__':
    main()
