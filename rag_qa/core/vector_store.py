# 该脚本用于: 向量存储和检索.
# 核心流程: 文档向量生成(BGE-M3) -> 向量入库(Milvus) -> 混合检索(稠密 + 稀疏向量) -> 结果去重 -> 重排序 -> 返回精准文档.
# BGE-M3模型介绍: 是一款超全能的文本'翻译器' + '搜索引擎', 能把文字转成词向量, 帮计算机快速理解和检索信息.

# 模型设备相关: 判断GPU是否可用, 为模型选择运行设备.
import torch.cuda
# 导入 BGE-M3 嵌入函数，用于生成文档和查询的向量表示
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入 Milvus 相关类，用于操作向量数据库
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入 Document 类，用于创建文档对象
from langchain_core.documents import Document
# 导入 CrossEncoder，用于重排序
from sentence_transformers import CrossEncoder
# 导入 hashlib 模块，用于生成唯一 ID 的哈希值
import hashlib
import sys, os


# todo 1. 路径配置模块.
local_path = os.path.abspath(os.path.dirname(__file__))
rag_qa_path = os.path.abspath(os.path.dirname(local_path))
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from base.config import Config
from base.logger import logger

# todo 2.初始化全局配置.
conf = Config()


# todo 3.定义VectorStore类: 封装向量库的核心操作.
class VectorStore:
    # todo 3.1 初始化方法.
    def __init__(
        self,
        collection_name=conf.MILVUS_COLLECTION_NAME,
        host=conf.MILVUS_HOST,
        port=conf.MILVUS_PORT,
        database=conf.MILVUS_DATABASE_NAME
    ):
        self.collection_name = collection_name
        self.host = host
        self.port = port
        self.database = database
        self.logger = logger

        # 选择模型运行设备 -> 优先使用GPU, 无GPU则用CPU
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.logger.info(f'使用设备: {self.device}')

        # 初始化BGE-Reranker重排序模型
        reranker_path = os.path.join(rag_qa_path, 'models', 'bge-reranker-large')
        self.reranker = CrossEncoder(reranker_path, device=self.device)

        # 初始化BGE-M3模型
        m3_path = os.path.join(rag_qa_path, 'models', 'bge-m3')
        self.embedding_function = BGEM3EmbeddingFunction(
            model_name_or_path=m3_path,
            use_fp16=(self.device == 'cuda'),
            device=self.device)

        # 获取BGE-M3稠密向量的维度: 固定输出1024维稠密向量
        self.dense_dim = self.embedding_function.dim['dense']

        # 初始化Milvus客户端
        self.client = MilvusClient(uri=f"http://{self.host}:{self.port}", db_name=self.database)

        # 创建新集合(若不存在) 或 加载已有集合
        self._create_or_load_collection()

    # todo 3.2 私有方法: 创建或加载集合.
    def _create_or_load_collection(self):
        if not self.client.has_collection(self.collection_name):
            # 创建集合 Schema
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            # 创建索引参数
            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2}
            )

            # 创建集合
            self.client.create_collection(collection_name=self.collection_name, schema=schema,
                                          index_params=index_params)
            logger.info(f"已创建集合 {self.collection_name}")
        else:
            logger.info(f"已加载集合 {self.collection_name}")

        self.client.load_collection(self.collection_name)

    # todo 3.3 将文档(子块) 转换为向量并插入Milvus.
    def add_documents(self, documents):
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_function(texts)
        data = []

        for i, doc in enumerate(documents):
            text_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()
            sparse_vector = {}
            row = embeddings['sparse'][[i]]
            indices = row.indices
            values = row.data

            for idx, value in zip(indices, values):
                sparse_vector[idx] = value

            data.append({
                "id": text_hash,
                "text": doc.page_content,
                "dense_vector": embeddings["dense"][i],
                "sparse_vector": sparse_vector,
                "parent_id": doc.metadata["parent_id"],
                "parent_content": doc.metadata["parent_content"],
                "source": doc.metadata.get("source", "unknown"),
                "timestamp": doc.metadata.get("timestamp", "unknown")
            })

        if data:
            self.client.upsert(collection_name=self.collection_name, data=data)
            logger.info(f'已插入/更新 {len(data)} 条数据到集合 {self.collection_name}')

    # todo 3.4 混合检索(稠密 + 稀疏) + 重排序.
    def hybrid_search_with_rerank(self, query, k=conf.RETRIEVAL_K, source_filter=None):
        # 使用 BGE-M3 生成查询嵌入
        query_embeddings = self.embedding_function([query])
        dense_query_vector = query_embeddings["dense"][0]

        sparse_query_vector = {}
        row = query_embeddings["sparse"][[0]]
        indices = row.indices
        values = row.data
        for idx, value in zip(indices, values):
            sparse_query_vector[idx] = value

        # 构建过滤表达式
        filter_expr = f"source == '{source_filter}'" if source_filter else ""

        # 稠密向量检索请求
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field='dense_vector',
            param={'metric_type': 'IP', "params": {'nprobe': 10}},
            limit=k,
            expr=filter_expr
        )

        # 稀疏向量检索请求
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field='sparse_vector',
            param={'metric_type': 'IP', "params": {}},
            limit=k,
            expr=filter_expr
        )

        # 加权排序器: 稠密1.0 + 稀疏0.7
        ranker = WeightedRanker(1.0, 0.7)

        # 执行混合检索
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=ranker,
            limit=k,
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"]
        )[0]

        # 转换为 LangChain Document
        sub_chunks = [self._doc_from_hit(hit["entity"]) for hit in results]

        # 提取去重的父文档
        parent_docs = self._get_unique_parent_docs(sub_chunks)

        # 重排序
        if len(parent_docs) < 2:
            return parent_docs[:conf.CANDIDATE_M]

        if parent_docs:
            pairs = [[query, doc.page_content] for doc in parent_docs]
            scores = self.reranker.predict(pairs)
            ranked_parent_docs = [doc for _, doc in sorted(zip(scores, parent_docs), reverse=True)]
        else:
            ranked_parent_docs = []

        return ranked_parent_docs[:conf.CANDIDATE_M]

    # todo 3.5 从子块列表中提取去重的父文档.
    def _get_unique_parent_docs(self, sub_chunks):
        parent_contents = set()
        unique_docs = []
        for chunk in sub_chunks:
            parent_content = chunk.metadata.get("parent_content", chunk.page_content)
            if parent_content and parent_content not in parent_contents:
                unique_docs.append(Document(page_content=parent_content, metadata=chunk.metadata))
                parent_contents.add(parent_content)
        return unique_docs

    # todo 3.6 将Milvus结果转换为 LangChain Document对象.
    def _doc_from_hit(self, hit):
        return Document(
            page_content=hit.get("text"),
            metadata={
                "parent_id": hit.get("parent_id"),
                "parent_content": hit.get("parent_content"),
                "source": hit.get("source"),
                "timestamp": hit.get("timestamp")
            }
        )


# todo 4.测试代码.
if __name__ == '__main__':
    vector_store = VectorStore()
    query = '如何申请退货退款'
    results = vector_store.hybrid_search_with_rerank(query, source_filter='products')
    print(f'检索结果数量: {len(results)}')
    for doc in results:
        print(f'文档内容: {doc.page_content[:100]}...')
