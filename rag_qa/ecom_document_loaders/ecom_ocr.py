# 该脚本用于: OCR引擎工厂 -> 优先使用GPU加速版, 无GPU则回退CPU版.

import os
import sys

# 路径配置
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from base.logger import logger


def get_ocr():
    """获取OCR引擎实例, 优先CUDA版, 回退CPU版.

    :return: OCR引擎对象
    """
    try:
        from rapidocr_paddle import RapidOCR
        ocr = RapidOCR()
        logger.info("OCR引擎: rapidocr_paddle (GPU加速)")
        return ocr
    except ImportError:
        pass

    try:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
        logger.info("OCR引擎: rapidocr_onnxruntime (CPU)")
        return ocr
    except ImportError:
        logger.error("无法加载任何OCR引擎, 请安装 rapidocr-onnxruntime 或 rapidocr-paddle")
        return None


if __name__ == '__main__':
    ocr = get_ocr()
    print(f"OCR引擎: {ocr}")
