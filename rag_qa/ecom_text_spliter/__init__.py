# 电商文本分块器模块 -> 条件导入, 支持优雅降级.

try:
    from rag_qa.ecom_text_spliter.ecom_chinese_recursive_text_splitter import ChineseRecursiveTextSplitter
except ImportError:
    ChineseRecursiveTextSplitter = None

try:
    from rag_qa.ecom_text_spliter.ecom_model_text_spliter import AliTextSplitter
except ImportError:
    AliTextSplitter = None
