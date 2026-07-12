# 电商文档数据目录

此目录存放各业务类别的知识文档，用于向量化存储到Milvus并进行RAG检索。

## 目录结构
```
ecom_data/
├── products_data/       # 商品相关文档 (产品说明、规格参数、使用指南等)
├── orders_data/         # 订单相关文档 (下单流程、订单管理说明等)
├── after_sales_data/    # 售后相关文档 (退换货政策、保修说明等)
├── promotion_data/      # 促销相关文档 (优惠券规则、活动说明等)
└── logistics_data/      # 物流相关文档 (配送政策、物流FAQ等)
```

## 支持的文件格式
- .txt  - 纯文本文件
- .pdf  - PDF文档 (自动OCR)
- .docx - Word文档 (含表格)
- .ppt/.pptx - PPT演示文稿
- .jpg/.png - 图片 (OCR识别文字)
- .md   - Markdown文档

## 使用方法
1. 将电商业务文档按类别放入对应子目录
2. 运行数据处理模式导入向量库:
   ```
   python -m rag_qa.main --data-processing --data-dir ./rag_qa/data/ecom_data
   ```
