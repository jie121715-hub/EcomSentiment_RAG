# 电商文档加载器模块 -> 条件导入, 支持优雅降级.

try:
    from rag_qa.ecom_document_loaders.ecom_pdfloader import OCRPDFLoader
except ImportError:
    OCRPDFLoader = None

try:
    from rag_qa.ecom_document_loaders.ecom_docloader import OCRDOCLoader
except ImportError:
    OCRDOCLoader = None

try:
    from rag_qa.ecom_document_loaders.ecom_pptloader import OCRPPTLoader
except ImportError:
    OCRPPTLoader = None

try:
    from rag_qa.ecom_document_loaders.ecom_imgloader import OCRIMGLoader
except ImportError:
    OCRIMGLoader = None
