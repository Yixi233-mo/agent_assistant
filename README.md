# Agent Assistant - 本地 AI 助手

基于 Ollama 的本地智能助手，具备工具调用、对话记忆、Web 接口和异步流式交互能力。

## 🚀 特性

- **工具调用**：支持文件读取、Shell 执行、网络搜索
- **对话记忆**：多轮对话上下文追踪，自动压缩历史
- **Web 界面**：美观的聊天 UI，支持实时流式响应
- **异步流式**：Server-Sent Events (SSE) 实时显示思考过程
- **本地部署**：基于 Ollama，数据完全本地化

## 📋 环境要求

- Python 3.10+
- Ollama（本地运行）
- 已下载模型：`qwen2.5:7b` 或 `llama3:8b`

## 🔧 安装步骤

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
# 推荐模型
ollama pull qwen2.5:7b

# 备选模型
ollama pull llama3:8b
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

## 📁 项目结构

```
agent_assistant/
├── app.py              # FastAPI 主服务
├── agent.py            # Agent 核心（ReAct 循环）
├── tools.py            # 工具定义（文件/Shell/搜索）
├── memory.py           # 对话记忆管理
├── static/
│   └── index.html      # Web UI 界面
├── requirements.txt    # Python 依赖
└── README.md          # 项目说明
```

## 🛠️ 可用工具

| 工具名 | 功能 | 示例 |
|--------|------|------|
| `read_file` | 读取本地文件 | "读取 config.py" |
| `execute_shell` | 执行终端命令 | "列出当前目录文件" |
| `web_search` | 网络搜索 | "搜索 Python 最佳实践" |

## 🔒 安全限制

- **Shell 执行**：30秒超时，禁止危险命令（rm -rf / 等）
- **文件读取**：禁止敏感路径（/etc/passwd, ~/.ssh 等）
- **对话记忆**：最多保留 10 轮，超出自动压缩

## 🎨 Web UI 特性

- 实时流式显示思考过程
- 工具调用可视化
- 对话统计（轮数、工具调用次数）
- 一键清空历史
- 响应式设计

## 📊 项目亮点

1. **完整的 ReAct 实现**：思考→行动→观察循环，支持多轮工具调用
2. **异步流式响应**：SSE 实时推送，用户体验好
3. **智能记忆管理**：滑动窗口 + 摘要压缩，平衡效果和成本
4. **模块化设计**：工具、记忆、Agent 分离，易于扩展
5. **生产级代码**：类型注解、错误处理、日志记录

## 🧪 测试用例

```python
# 测试 1: 简单问答
"你好！"

# 测试 2: 工具调用
"帮我读取 requirements.txt 文件"

# 测试 3: 网络搜索
"搜索 Python FastAPI 最新教程"

# 测试 4: Shell 命令
"列出当前目录的所有文件"

# 测试 5: 多轮对话
"我的名字是张三"
"我叫什么名字？"
```

## 🔧 自定义配置

修改 `agent.py` 中的 Agent 初始化：

```python
agent = Agent(
    model_name="llama3:8b",      # 更换模型
    max_iterations=10,           # 增加推理轮数
    temperature=0.9,             # 调整创造性
    base_url="http://192.168.1.100:11434"  # 远程 Ollama
)
```

## 🐛 故障排查

### Ollama 连接失败

```bash
# 检查 Ollama 是否运行
curl http://localhost:11434/api/tags

# 重启 Ollama
ollama serve
```

### 模型未找到

```bash
# 查看已下载模型
ollama list

# 下载模型
ollama pull qwen2.5:7b
```

### 端口被占用

```bash
# 修改 app.py 中的端口
uvicorn.run("app:app", port=8001)
```

## 📈 扩展方向

1. **添加工具**：在 `tools.py` 中新增 `@tool` 装饰的函数
2. **切换模型**：修改 `agent.py` 的 `model_name` 参数
3. **持久化记忆**：将 `ConversationMemory` 改为数据库存储
4. **多用户支持**：为每个会话创建独立的 Agent 实例
5. **RAG 集成**：添加向量数据库，实现知识库检索

## 📝 技术栈

- **FastAPI** - 现代 Web 框架
- **LangChain** - LLM 应用开发
- **Ollama** - 本地模型推理
- **Pydantic** - 数据验证
- **SSE** - 流式响应

## 📄 许可证

MIT License

## 👨‍💻 作者

AI Assistant Project

---

**提示**：首次运行需要下载模型，可能需要几分钟。确保 Ollama 服务已启动！
