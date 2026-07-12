# 该脚本用于: RAG评估脚本 -> 基于RAGAS框架评估RAG系统的问答质量.
# 评估指标: 忠实度(Faithfulness), 答案相关性(Answer Relevancy), 上下文精确率(Context Precision), 上下文召回率(Context Recall)

import os
import sys
import json

# 路径配置
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from base.logger import logger


def evaluate_rag(eval_data_path="rag_evaluate_data.json", model_type="openai"):
    """使用RAGAS框架评估RAG系统.

    :param eval_data_path: 评估数据文件路径
    :param model_type: 评估模型类型 ("openai" 或 "ollama")
    """
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from datasets import Dataset
    except ImportError as e:
        logger.error(f"缺少RAGAS依赖: {e}, 请安装: pip install ragas datasets")
        return

    # 加载评估数据
    if not os.path.exists(eval_data_path):
        logger.error(f"评估数据文件不存在: {eval_data_path}")
        return

    with open(eval_data_path, "r", encoding="utf-8") as f:
        eval_samples = json.load(f)

    # 转换为Dataset格式
    dataset = Dataset.from_list(eval_samples)

    # 选择评估模型
    if model_type == "openai":
        from langchain_openai import ChatOpenAI
        from base.config import config
        eval_llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.DASHSCOPE_BASE_URL
        )
    elif model_type == "ollama":
        from langchain_ollama import ChatOllama
        eval_llm = ChatOllama(model="qwen2.5:7b")
    else:
        logger.error(f"不支持的评估模型类型: {model_type}")
        return

    # 执行评估
    logger.info("开始RAGAS评估...")
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    try:
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=eval_llm
        )
        logger.info(f"RAGAS评估结果:\n{result}")
        print(f"评估结果:\n{result}")
    except Exception as e:
        logger.error(f"RAGAS评估失败: {e}")


if __name__ == '__main__':
    evaluate_rag("rag_evaluate_data.json", model_type="openai")
