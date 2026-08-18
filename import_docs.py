"""
文档导入脚本：向 Milvus 知识库导入测试数据
==========================================

使用方法：
  python import_docs.py
  
说明：
  - 自动使用本地 BGE 模型（models/models/BAAI--bge-base-zh-v1.5）
  - 自动连接 Milvus（192.168.10.100:19530）
  - 导入测试文档到 agent_knowledge 集合
"""

import logging
from rag import RAGEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def main():
    # 初始化 RAG 引擎（自动使用本地 BGE 模型）
    print("正在初始化 RAG 引擎...")
    rag = RAGEngine()
    
    # 清空旧数据
    print("清空旧数据...")
    rag.clear()
    
    # 准备测试文档
    docs = [
        {
            "source": "RAG基础知识.md",
            "content": """
            RAG（Retrieval-Augmented Generation，检索增强生成）是一种结合检索和生成的技术方案。
            它的核心思想是：先从外部知识库检索相关信息，再将检索结果作为上下文输入给大语言模型，让模型基于真实数据生成回答。
            
            RAG 的主要优势：
            1. 解决大模型知识过时问题（通过检索最新文档）
            2. 减少幻觉（模型基于真实数据回答）
            3. 可追溯（可以定位答案来源）
            
            RAG 的核心流程：
            1. 文档预处理：解析 PDF/TXT/MD 等格式
            2. 文档切片：将长文档切分为小段（chunk）
            3. 向量化：使用 Embedding 模型将文本转为向量
            4. 索引构建：将向量存入 FAISS/Milvus 等向量数据库
            5. 检索：根据用户查询检索最相关的文档片段
            6. 生成：将检索结果和用户问题一起交给 LLM 生成回答
            """
        },
        {
            "source": "向量数据库选型.md",
            "content": """
            向量数据库选型对比：
            
            FAISS：
            - 优点：开源免费，单机性能强，支持 IVF 索引
            - 缺点：不支持分布式，需要自己管理
            - 适用场景：10 万条以内的小规模数据
            
            Milvus：
            - 优点：支持分布式，内置高可用，有 GUI 管理工具
            - 缺点：部署复杂，资源占用高
            - 适用场景：百万级以上的大规模数据
            
            索引类型选择：
            - IndexFlatIP: 暴力搜索，精确但慢，适合 <1 万条
            - IndexIVFFlat: 倒排索引，快但需要训练，适合 1-100 万条
            - HNSW: 图索引，召回率高，但内存占用大
            """
        },
        {
            "source": "Embedding模型对比.md",
            "content": """
            Embedding 模型对比：
            
            BGE-base-zh（智源研究院）：
            - 中文检索准确率：88%
            - 维度：768
            - 部署：本地部署，延迟 50ms
            - 适用场景：中文为主的业务
            
            E5-base（微软）：
            - 多语言准确率：85%
            - 维度：768
            - 部署：本地部署，延迟 60ms
            - 适用场景：多语言混合场景
            
            OpenAI ada-002：
            - 通用准确率：90%
            - 维度：1536
            - 部署：API 调用，成本 $0.0001/1K tokens
            - 适用场景：对准确率要求极高，不介意成本
            """
        },
        {
            "source": "Agent架构设计.md",
            "content": """
            Agent 架构设计要点：
            
            ReAct 模式：
            - 核心：思考(Thought) → 行动(Action) → 观察(Observation) 循环
            - 优点：逻辑清晰，易于调试
            - 缺点：每步都要调用 LLM，成本高
            
            工具调用（Function Calling）：
            - 模型输出 JSON 格式的工具调用指令
            - 框架解析 JSON 并执行对应函数
            - 将执行结果返回给模型，继续推理
            
            记忆管理：
            - 短期记忆：滑动窗口，保留最近 N 轮对话
            - 长期记忆：向量数据库存储历史对话摘要
            - 摘要压缩：超出窗口时，用 LLM 生成历史摘要
            """
        },
        {
            "source": "项目部署指南.md",
            "content": """
            Agent Assistant 项目部署：
            
            技术栈：
            - Web 框架：FastAPI + Uvicorn
            - LLM：Ollama (qwen3:8b)
            - 向量数据库：Milvus v3.0.0 (Docker 部署)
            - Embedding：BAAI/bge-base-zh-v1.5
            
            启动步骤：
            1. 确保 Ollama 运行：ollama serve
            2. 确保 Milvus 运行：docker compose up -d (在 milvus 目录)
            3. 激活 conda 环境：conda activate agent_assistant
            4. 启动服务：python app.py
            
            API 接口：
            - POST /chat - 同步聊天
            - POST /chat/stream - 流式聊天 (SSE)
            - GET /history - 获取历史
            - DELETE /history - 清空历史
            """
        }
    ]
    
    # 导入文档
    print(f"\n开始导入 {len(docs)} 篇文档...")
    total_chunks = 0
    for i, doc in enumerate(docs, 1):
        print(f"\n[{i}/{len(docs)}] 导入: {doc['source']}")
        chunks = rag.import_text(doc["content"], source=doc["source"])
        total_chunks += chunks
        print(f"  ✓ 生成 {chunks} 个 chunks")
    
    # 显示统计
    stats = rag.get_stats()
    print("\n" + "=" * 60)
    print("导入完成！")
    print("=" * 60)
    print(f"Collection: {stats['collection']}")
    print(f"总 Chunks: {stats['entity_count']}")
    print(f"Embedding 维度: {stats['embedding_dim']}")
    print(f"Milvus 地址: {stats['host']}")
    print("=" * 60)

if __name__ == "__main__":
    main()
