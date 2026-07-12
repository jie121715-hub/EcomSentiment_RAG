# 该脚本用于: PPT/PPTX文档加载器 -> 基于python-pptx, 提取文本框、表格和图片文字.

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from langchain_core.documents import Document
from base.logger import logger


class OCRPPTLoader:
    """PPT/PPTX文档加载器: 提取幻灯片中的文本内容."""

    def __init__(self, file_path):
        self.file_path = file_path

    def load(self):
        """加载PPTX文件, 返回Document列表.

        :return: list[Document]
        """
        documents = []
        try:
            from pptx import Presentation
            prs = Presentation(self.file_path)
            full_text = []

            for slide_num, slide in enumerate(prs.slides, 1):
                slide_text = []
                for shape in slide.shapes:
                    # 提取文本框
                    if shape.has_text_frame:
                        for para in shape.text_frame.paragraphs:
                            if para.text.strip():
                                slide_text.append(para.text.strip())
                    # 提取表格
                    if shape.has_table:
                        for row in shape.table.rows:
                            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                            if row_text:
                                slide_text.append(" | ".join(row_text))

                if slide_text:
                    full_text.append(f"--- 幻灯片 {slide_num} ---\n" + "\n".join(slide_text))

            if full_text:
                content = "\n\n".join(full_text)
                documents.append(Document(
                    page_content=content,
                    metadata={"source_file": self.file_path, "type": "pptx"}
                ))
                logger.info(f"PPTX加载成功: {self.file_path}, 幻灯片数: {len(prs.slides)}")

        except Exception as e:
            logger.error(f"PPTX加载失败 {self.file_path}: {e}")

        return documents
