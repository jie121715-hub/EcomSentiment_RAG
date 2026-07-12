# 该脚本用于: 中文递归文本分块器 -> 适配中文电商文本的层级结构.

from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChineseRecursiveTextSplitter(RecursiveCharacterTextSplitter):
    """中文递归文本分块器: 按照中文标点优先级递归切分."""

    def __init__(self, chunk_size=300, chunk_overlap=50):
        # 中文分隔符优先级: 段落 > 换行 > 句号/问号/感叹号 > 分号 > 逗号 > 空格
        separators = [
            "\n\n",     # 段落分隔
            "\n",       # 换行
            "。",       # 句号
            "？",       # 问号
            "！",       # 感叹号
            "；",       # 分号
            "，",       # 逗号
            "、",       # 顿号
            " ",        # 空格
            "",         # 字符级回退
        ]
        super().__init__(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False,
        )


if __name__ == '__main__':
    splitter = ChineseRecursiveTextSplitter(chunk_size=100, chunk_overlap=20)
    test_text = "欢迎来到我们的电商平台。我们提供优质的商品和售后服务。如有任何问题，请随时联系客服。"
    chunks = splitter.split_text(test_text)
    for i, chunk in enumerate(chunks):
        print(f"块{i}: {chunk}")
