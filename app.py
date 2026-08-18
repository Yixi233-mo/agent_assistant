"""
FastAPI Web 服务模块
===================
提供 RESTful API 和 Web UI：
- POST /chat - 同步聊天接口
- POST /chat/stream - 异步流式聊天接口（SSE）
- GET /history - 获取对话历史
- DELETE /history - 清空对话历史
- GET / - Web UI 界面
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
import json
import asyncio

from agent import Agent


# ========== FastAPI 应用 ==========

app = FastAPI(
    title="Agent Assistant API",
    description="基于 Ollama 的本地 AI 助手，支持工具调用和流式响应",
    version="1.0.0"
)

# 全局 Agent 实例
agent = Agent(
    model_name="qwen3:8b",
    max_iterations=5,
    temperature=0.7
)


# ========== 请求/响应模型 ==========

class ChatRequest(BaseModel):
    message: str
    stream: Optional[bool] = False


class ChatResponse(BaseModel):
    response: str
    tool_calls: list
    iterations: int


class HistoryResponse(BaseModel):
    messages: list
    stats: dict


# ========== API 端点 ==========

@app.get("/", response_class=HTMLResponse)
async def get_web_ui():
    """返回 Web UI 界面"""
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>Web UI 未找到</h1><p>请确保 static/index.html 存在</p>",
            status_code=404
        )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    同步聊天接口
    
    Args:
        request: 包含 message 和 stream 参数
        
    Returns:
        ChatResponse: 包含回复、工具调用记录和迭代次数
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")
    
    try:
        result = agent.run(request.message)
        return ChatResponse(
            response=result["response"],
            tool_calls=result["tool_calls"],
            iterations=result["iterations"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent 执行失败: {str(e)}")


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    异步流式聊天接口（Server-Sent Events）
    
    Args:
        request: 包含 message 参数
        
    Returns:
        StreamingResponse: SSE 格式的流式响应
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")
    
    async def event_generator():
        try:
            async for event in agent.run_stream(request.message):
                # 将每个事件转换为 SSE 格式
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            
            # 发送结束信号
            yield f"data: {json.dumps({'type': 'end'})}\n\n"
        except Exception as e:
            error_event = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # 禁用 Nginx 缓冲
        }
    )


@app.get("/history", response_model=HistoryResponse)
async def get_history():
    """
    获取对话历史
    
    Returns:
        HistoryResponse: 包含消息列表和统计信息
    """
    return HistoryResponse(
        messages=agent.memory.get_history(),
        stats=agent.memory.get_stats()
    )


@app.delete("/history")
async def clear_history():
    """
    清空对话历史
    
    Returns:
        成功消息
    """
    agent.memory.clear()
    return {"message": "对话历史已清空"}


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "ok",
        "model": agent.model_name,
        "tools": [t.name for t in agent.tools]
    }


# ========== 启动入口 ==========

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("Agent Assistant 服务启动")
    print("=" * 60)
    print(f"模型: {agent.model_name}")
    print(f"工具: {[t.name for t in agent.tools]}")
    print(f"地址: http://localhost:8000")
    print(f"文档: http://localhost:8000/docs")
    print("=" * 60)
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
