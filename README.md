# Agent Assistant - 本地 AI 助手

基于 Ollama 的本地智能助手，具备工具调用、对话记忆、Web 接口和异步流式交互能力。

## 🚀 特性

- **工具调用**：支持文件读取、Shell 执行、网络搜索、知识库检索
- **对话记忆**：多轮对话上下文追踪，自动压缩历史
- **Web 界面**：美观的聊天 UI，支持实时流式响应
- **异步流式**：Server-Sent Events (SSE) 实时显示思考过程
- **本地部署**：基于 Ollama，数据完全本地化
- **RAG 集成**：连接 Milvus 向量数据库，实现知识库语义检索

## 📋 环境要求

- Python 3.10+
- Ollama（本地运行）
- Milvus（可选，用于 RAG 知识库）

##  安装步骤

### 1. 安装 Ollama

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows
# 下载安装包：https://ollama.com/download
```

### 2. 下载模型

```bash
ollama pull qwen3:8b
```

### 3. 启动 Ollama 服务

```bash
ollama serve
```

### 4. 安装 Python 依赖

```bash
cd agent_assistant
pip install -r requirements.txt
```

## 🎯 使用方法

### 启动服务

```bash
python app.py
```

服务启动后：
- **Web UI**: http://localhost:8000
- **API 文档**: http://localhost:8000/docs
- **健康检查**: http://localhost:8000/health

### API 接口

#### 1. 同步聊天

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "帮我读取 requirements.txt"}'
```

#### 2. 流式聊天（SSE）

```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "搜索 Python FastAPI 教程"}'
```

#### 3. 获取历史

```bash
curl http://localhost:8000/history
```

#### 4. 清空历史

```bash
curl -X DELETE http://localhost:8000/history
```

##  项目结构

```
agent_assistant/
├── app.py              # FastAPI 主服务
├── agent.py            # Agent 核心（ReAct 循环）
├── tools.py            # 工具定义（文件/Shell/搜索/知识库）
├── memory.py           # 对话记忆管理
├── rag.py              # RAG 模块（Milvus 向量检索）
├── import_docs.py      # 文档导入脚本
├── static/
│   └── index.html      # Web UI 界面
├── requirements.txt    # Python 依赖
└── README.md           # 项目说明
```

## 🛠️ 可用工具

| 工具名 | 功能 | 示例 |
|--------|------|------|
| `read_file` | 读取本地文件 | "读取 config.py" |
| `execute_shell` | 执行终端命令 | "列出当前目录文件" |
| `web_search` | 网络搜索 | "搜索 Python 最佳实践" |
| `knowledge_search` | 知识库语义检索 | "什么是 RAG 技术？" |

## 🔒 安全限制

- **Shell 执行**：30秒超时，禁止危险命令（rm -rf / 等）
- **文件读取**：禁止敏感路径（/etc/passwd, ~/.ssh 等）
- **对话记忆**：最多保留 10 轮，超出自动压缩

##  项目亮点

1. **完整的 ReAct 实现**：思考→行动→观察循环，支持多轮工具调用
2. **异步流式响应**：SSE 实时推送，用户体验好
3. **智能记忆管理**：滑动窗口 + 摘要压缩，平衡效果和成本
4. **RAG 知识库**：连接 Milvus 向量数据库，支持语义检索
5. **模块化设计**：工具、记忆、Agent、RAG 分离，易于扩展

## 📝 技术栈

- **FastAPI** - 现代 Web 框架
- **LangChain** - LLM 应用开发
- **Ollama** - 本地模型推理
- **Milvus** - 向量数据库
- **Pydantic** - 数据验证
- **SSE** - 流式响应

##  许可证

MIT License
