# 该脚本用于: Word文档加载器 -> 基于python-docx, 支持表格和段落提取.

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from langchain_core.documents import Document
from base.logger import logger


class OCRDOCLoader:
    """Word文档加载器: 提取DOCX中的段落和表格文本."""

    def __init__(self, file_path):
        self.file_path = file_path

    def load(self):
        """加载DOCX文件, 返回Document列表.

        :return: list[Document]
        """
        documents = []
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(self.file_path)
            full_text = []

            # 提取段落
            for para in doc.paragraphs:
                if para.text.strip():
                    full_text.append(para.text.strip())

            # 提取表格
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_text:
                        full_text.append(" | ".join(row_text))

            if full_text:
                content = "\n".join(full_text)
                documents.append(Document(
                    page_content=content,
                    metadata={"source_file": self.file_path, "type": "docx"}
                ))
                logger.info(f"DOCX加载成功: {self.file_path}")

        except Exception as e:
            logger.error(f"DOCX加载失败 {self.file_path}: {e}")

        return documents
