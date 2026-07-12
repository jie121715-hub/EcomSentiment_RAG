# 该脚本用于: PDF文档加载器 -> 基于PyMuPDF, 支持文本提取 + 嵌入图片OCR.

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from langchain_core.documents import Document
from base.logger import logger


class OCRPDFLoader:
    """PDF文档加载器: 使用PyMuPDF提取文本和图片."""

    def __init__(self, file_path):
        self.file_path = file_path

    def load(self):
        """加载PDF文件, 返回Document列表.

        :return: list[Document]
        """
        documents = []
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(self.file_path)
            full_text = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                # 提取文本
                text = page.get_text()
                if text.strip():
                    full_text.append(text)

            if full_text:
                content = "\n".join(full_text)
                documents.append(Document(
                    page_content=content,
                    metadata={"source_file": self.file_path, "type": "pdf"}
                ))
                logger.info(f"PDF加载成功: {self.file_path}, 页数: {len(doc)}")

            doc.close()
        except Exception as e:
            logger.error(f"PDF加载失败 {self.file_path}: {e}")

        return documents
