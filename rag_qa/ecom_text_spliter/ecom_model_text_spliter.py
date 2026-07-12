# 该脚本用于: 基于模型的语义文本分块器 -> 使用ModelScope的BERT文档分割模型.

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from base.logger import logger


class AliTextSplitter:
    """阿里中文优化文本分割器 (基于ModelScope BERT文档分割模型)."""

    def __init__(self, chunk_size=300, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载ModelScope文档分割模型."""
        try:
            from modelscope.pipelines import pipeline
            self.model = pipeline(
                task='document-segmentation',
                model='damo/nlp_bert_document-segmentation_chinese-base'
            )
            logger.info("AliTextSplitter 模型加载成功")
        except Exception as e:
            logger.warning(f"AliTextSplitter 模型加载失败, 将使用简单分块: {e}")
            self.model = None

    def split_text(self, text):
        """对文本进行语义分块.

        :param text: 输入文本
        :return: 分块后的文本列表
        """
        if self.model is not None:
            try:
                result = self.model(text)
                return result.get('text', [text]) if result else [text]
            except Exception as e:
                logger.warning(f"语义分块失败, 回退简单分块: {e}")

        # 简单回退: 按chunk_size切分
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            if chunk.strip():
                chunks.append(chunk)
        return chunks if chunks else [text]

    def split_documents(self, documents):
        """对Document列表进行分块.

        :param documents: Document对象列表
        :return: 分块后的Document列表
        """
        from langchain_core.documents import Document
        result = []
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            for chunk in chunks:
                result.append(Document(
                    page_content=chunk,
                    metadata=doc.metadata.copy()
                ))
        return result


if __name__ == '__main__':
    splitter = AliTextSplitter(chunk_size=100, chunk_overlap=20)
    test = "电商平台的售后服务是用户体验的重要组成部分。良好的退货政策能提升用户信任度。"
    result = splitter.split_text(test)
    print(f"分块结果: {result}")
