# 该脚本用于: 图片文档加载器 -> 基于OCR提取图片中的文字.

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from langchain_core.documents import Document
from rag_qa.ecom_document_loaders.ecom_ocr import get_ocr
from base.logger import logger


class OCRIMGLoader:
    """图片加载器: 使用OCR提取图片中的文字."""

    def __init__(self, file_path):
        self.file_path = file_path
        self.ocr = get_ocr()

    def load(self):
        """加载图片文件, 返回Document列表.

        :return: list[Document]
        """
        documents = []
        if self.ocr is None:
            logger.error("OCR引擎不可用, 无法加载图片")
            return documents

        try:
            result = self.ocr(self.file_path)
            if result and len(result) > 0:
                texts = []
                for item in result:
                    if item[1]:  # 识别的文字
                        texts.append(item[1])

                if texts:
                    content = "\n".join(texts)
                    documents.append(Document(
                        page_content=content,
                        metadata={"source_file": self.file_path, "type": "image"}
                    ))
                    logger.info(f"图片OCR加载成功: {self.file_path}")

        except Exception as e:
            logger.error(f"图片加载失败 {self.file_path}: {e}")

        return documents
