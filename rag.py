"""
RAG 模块：连接 Milvus 向量数据库，实现文档导入和语义检索
=========================================================

功能：
1. 连接远程 Milvus（192.168.10.100:19530）
2. 自动创建 Collection（如果不存在）
3. 文档切分 + 向量化 + 写入 Milvus
4. 语义检索：根据查询返回最相关的文档片段
"""

import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("RAG")

# ============================================================
# 配置
# ============================================================
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MILVUS_HOST = "192.168.2.169"
MILVUS_PORT = 19530
COLLECTION_NAME = "agent_knowledge"
# 优先使用本地已下载的 BGE 模型（通过 ModelScope 下载）
_LOCAL_BGE_PATH = os.path.join(
    BASE_DIR,
    "models", "models", "BAAI--bge-base-zh-v1.5", "snapshots", "master"
)
EMBEDDING_MODEL = _LOCAL_BGE_PATH if os.path.isdir(_LOCAL_BGE_PATH) else "BAAI/bge-base-zh-v1.5"
EMBEDDING_DIM = 768
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
TOP_K = 5
SIMILARITY_THRESHOLD = 0.5


@dataclass
class SearchResult:
    """检索结果"""
    text: str
    score: float
    source: str = ""
    chunk_id: int = 0


class RAGEngine:
    """RAG 引擎：管理 Milvus 连接、文档导入和语义检索"""

    def __init__(
        self,
        host: str = MILVUS_HOST,
        port: int = MILVUS_PORT,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model

        # 初始化 Embedding 模型
        logger.info(f"加载 Embedding 模型: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Embedding 维度: {self.embedding_dim}")

        # 初始化文本切分器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "],
        )

        # 连接 Milvus
        self._connect_milvus()
        self._ensure_collection()

    def _connect_milvus(self):
        """连接 Milvus 服务"""
        try:
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port,
                timeout=10,
            )
            logger.info(f"✅ 已连接 Milvus: {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"❌ 连接 Milvus 失败: {e}")
            raise

    def _ensure_collection(self):
        """确保 Collection 存在，不存在则创建"""
        if utility.has_collection(self.collection_name):
            self.collection = Collection(self.collection_name)
            logger.info(f"✅ 已加载 Collection: {self.collection_name}")
        else:
            # 创建 Collection
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=1024),
                FieldSchema(name="chunk_id", dtype=DataType.INT64),
            ]
            schema = CollectionSchema(fields, description="Agent 知识库")
            self.collection = Collection(self.collection_name, schema)

            # 创建 IVF_FLAT 索引（适合 10 万级数据）
            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "COSINE",
                "params": {"nlist": 128},
            }
            self.collection.create_index("embedding", index_params)
            logger.info(f"✅ 已创建 Collection: {self.collection_name}")

        # 加载到内存
        self.collection.load()

    def import_text(self, text: str, source: str = "manual_input") -> int:
        """
        导入文本到知识库

        Args:
            text: 原始文本
            source: 来源标识

        Returns:
            导入的 chunk 数量
        """
        # 切分文本
        chunks = self.text_splitter.split_text(text)
        if not chunks:
            logger.warning("文本切分后为空")
            return 0

        # 向量化
        embeddings = self.embedding_model.encode(chunks, normalize_embeddings=True)

        # 构建插入数据
        data = [
            embeddings.tolist(),                              # embedding
            chunks,                                           # text
            [source] * len(chunks),                           # source
            list(range(len(chunks))),                         # chunk_id
        ]

        # 插入 Milvus
        self.collection.insert(data)
        self.collection.flush()

        logger.info(f"✅ 已导入 {len(chunks)} 个 chunks，来源: {source}")
        return len(chunks)

    def import_file(self, file_path: str) -> int:
        """
        导入文件到知识库

        Args:
            file_path: 文件路径

        Returns:
            导入的 chunk 数量
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            logger.error(f"❌ 读取文件失败: {e}")
            return 0

        return self.import_text(text, source=file_path)

    def search(self, query: str, top_k: int = TOP_K) -> List[SearchResult]:
        """
        语义检索

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            检索结果列表（按相似度降序）
        """
        # 向量化查询
        query_embedding = self.embedding_model.encode([query], normalize_embeddings=True)

        # 检索参数
        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 10},
        }

        # 执行检索
        results = self.collection.search(
            data=query_embedding.tolist(),
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["text", "source", "chunk_id"],
        )

        # 格式化结果
        search_results = []
        for hits in results:
            for hit in hits:
                score = hit.score
                # 过滤低相似度结果
                if score < SIMILARITY_THRESHOLD:
                    continue
                search_results.append(SearchResult(
                    text=hit.entity.get("text", ""),
                    score=score,
                    source=hit.entity.get("source", ""),
                    chunk_id=hit.entity.get("chunk_id", 0),
                ))

        logger.info(f"🔍 检索 '{query[:30]}...' → {len(search_results)} 条结果")
        return search_results

    def get_stats(self) -> Dict:
        """获取知识库统计信息"""
        return {
            "collection": self.collection_name,
            "entity_count": self.collection.num_entities,
            "host": f"{self.host}:{self.port}",
            "embedding_model": self.embedding_model_name,
            "embedding_dim": self.embedding_dim,
        }

    def clear(self):
        """清空知识库"""
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            self._ensure_collection()
            logger.info(f"🗑️ 已清空知识库: {self.collection_name}")


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    print("=" * 60)
    print("RAG 模块测试")
    print("=" * 60)

    # 初始化
    rag = RAGEngine()

    # 导入测试文档
    test_text = """
    RAG（检索增强生成）是一种通过检索外部知识来增强大模型生成质量的技术。
    它的核心流程是：将用户问题转为向量 → 在向量数据库中检索最相似的文档片段 → 将检索结果和用户问题一起交给大模型生成回答。
    
    RAG 的主要优势包括：
    1. 解决大模型知识过时问题（通过检索最新文档）
    2. 减少幻觉（模型基于真实数据回答）
    3. 可追溯（可以定位答案来源）
    
    常用的向量数据库有 FAISS 和 Milvus。FAISS 适合小规模数据（10万条以内），
    Milvus 支持分布式部署，适合大规模数据（百万级以上）。
    
    常用的 Embedding 模型有 BGE（中文场景）、E5（多语言场景）和 OpenAI ada（英文场景）。
    BGE 在中文检索任务上表现优秀，且支持本地部署，数据不出境。
    """

    count = rag.import_text(test_text, source="test_doc")
    print(f"\n导入 {count} 个 chunks")

    # 检索测试
    queries = ["什么是RAG？", "向量数据库怎么选？", "Embedding 模型推荐"]
    for q in queries:
        print(f"\n🔍 查询: {q}")
        results = rag.search(q, top_k=2)
        for i, r in enumerate(results, 1):
            print(f"  [{i}] 相似度: {r.score:.3f} | 来源: {r.source}")
            print(f"      {r.text[:80]}...")

    # 统计
    stats = rag.get_stats()
    print(f"\n📊 知识库统计: {stats}")

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
