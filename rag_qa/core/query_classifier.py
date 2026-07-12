# 该脚本用于: 基于BERT模型实现查询分类器, 将用户查询分为'产品咨询'和'售后问题'两大类.
# 核心流程: 加载预训练BERT模型 -> 数据预处理 -> 模型训练 -> 模型评估 -> 预测查询类别
# 应用场景: 在RAG系统中, 可根据分类结果决定是否需要检索专业文档(例如: 售后问题需检索售后政策文档, 产品咨询直接检索商品信息)

# todo 1.导包
import json
import os, sys

# 路径配置
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

import torch
from base.logger import logger
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


# todo 2.定义QueryClassifier类: 封装BERT查询分类的完整流程.
class QueryClassifier:
    # todo 2.1 初始化方法.
    def __init__(self, model_path='../models/bert_query_classifier'):
        self.model_path = model_path
        # 加载BERT分词器
        bert_path = os.path.join(rag_qa_path, 'models', 'bert-base-chinese')
        self.tokenizer = BertTokenizer.from_pretrained(bert_path)
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f'使用设备: {self.device}')

        # 电商场景标签映射: 产品咨询 -> 0, 售后问题 -> 1
        self.label_map = {"产品咨询": 0, "售后问题": 1}
        self.load_model()

    # todo 2.2 加载模型.
    def load_model(self):
        if os.path.exists(self.model_path):
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            logger.info(f"加载模型: {self.model_path}")
        else:
            bert_path = os.path.join(rag_qa_path, 'models', 'bert-base-chinese')
            self.model = BertForSequenceClassification.from_pretrained(bert_path, num_labels=2)
            self.model.to(self.device)
            logger.info("初始化新 BERT 模型 (电商场景二分类)")

    # todo 2.3 保存模型.
    def save_model(self):
        self.model.save_pretrained(self.model_path)
        self.tokenizer.save_pretrained(self.model_path)
        logger.info(f"保存模型至: {self.model_path}")

    # todo 2.4 数据预处理.
    def preprocess_data(self, texts, labels):
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        return encodings, [self.label_map[label] for label in labels]

    # todo 2.5 创建数据集.
    def create_dataset(self, encodings, labels):
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                super().__init__()
                self.encodings = encodings
                self.labels = labels

            def __getitem__(self, idx):
                item = {key: val[idx] for key, val in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

            def __len__(self):
                return len(self.labels)

        return Dataset(encodings, labels)

    # todo 2.6 训练模型.
    def train_model(self, data_file="model_generic_5000.json"):
        if not os.path.exists(data_file):
            logger.error(f"数据集文件 {data_file} 不存在")
            raise FileNotFoundError(f"数据集文件 {data_file} 不存在")

        with open(data_file, "r", encoding="utf-8") as f:
            data = [json.loads(value) for value in f.readlines()]

        texts = [item["query"] for item in data]
        labels = [item["label"] for item in data]

        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )

        train_encodings, train_labels = self.preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self.preprocess_data(val_texts, val_labels)

        train_dataset = self.create_dataset(train_encodings, train_labels)
        val_dataset = self.create_dataset(val_encodings, val_labels)

        training_args = TrainingArguments(
            output_dir="./bert_results",
            num_train_epochs=3,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=20,
            weight_decay=0.01,
            logging_dir="./bert_logs",
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            save_total_limit=1,
            metric_for_best_model="eval_loss",
            fp16=False,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics
        )
        logger.info("开始训练 BERT 电商分类模型...")
        trainer.train()
        self.save_model()
        self.evaluate_model(val_texts, val_labels)

    # todo 2.7 计算评估指标.
    def compute_metrics(self, eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = (predictions == labels).mean()
        return {"accuracy": accuracy}

    # todo 2.8 评估模型.
    def evaluate_model(self, texts, labels):
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        dataset = self.create_dataset(encodings, labels)
        trainer = Trainer(model=self.model)
        predictions = trainer.predict(dataset)
        pred_labels = np.argmax(predictions.predictions, axis=-1)
        true_labels = labels

        logger.info("分类报告:")
        logger.info(classification_report(
            true_labels, pred_labels,
            target_names=["产品咨询", "售后问题"]
        ))
        logger.info("混淆矩阵:")
        logger.info(confusion_matrix(true_labels, pred_labels))

    # todo 2.9 预测类别 -> 产品咨询 或 售后问题.
    def predict_category(self, query):
        if self.model is None:
            logger.error("模型未训练或加载!")
            return '产品咨询'

        encoding = self.tokenizer(
            query,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**encoding)
            prediction = torch.argmax(outputs.logits, dim=1).item()

        return '售后问题' if prediction == 1 else '产品咨询'


# todo 3. 测试代码.
if __name__ == '__main__':
    classifier = QueryClassifier()
    # 测试分类
    tests = [
        "这件衣服是什么材质的",
        "如何申请退货退款",
        "手机支持NFC功能吗",
        "退款什么时候到账",
        "有没有优惠券可以领",
        "物流到哪了怎么查"
    ]
    for t in tests:
        result = classifier.predict_category(t)
        print(f"查询: {t} -> 类别: {result}")
