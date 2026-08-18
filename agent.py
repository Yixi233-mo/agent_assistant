"""
Agent 核心模块
==============
实现 ReAct 模式的智能助手：
- 思考(Thought) → 行动(Action) → 观察(Observation) 循环
- 支持工具调用、多轮对话、异步流式响应
"""

import json
import re
import asyncio
from typing import List, Dict, Any, AsyncGenerator
from datetime import datetime

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import ChatOllama

from tools import ALL_TOOLS, get_tool_by_name, get_tool_descriptions
from memory import ConversationMemory


class Agent:
    """ReAct Agent 智能助手"""
    
    def __init__(
        self,
        model_name: str = "qwen3:8b",
        max_iterations: int = 5,
        temperature: float = 0.7,
        base_url: str = "http://localhost:11434"
    ):
        """
        初始化 Agent
        
        Args:
            model_name: Ollama 模型名称
            max_iterations: 最大推理轮数（防死循环）
            temperature: 模型温度参数
            base_url: Ollama 服务地址
        """
        self.model_name = model_name
        self.max_iterations = max_iterations
        
        # 初始化 LLM
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url
        )
        
        # 绑定工具
        self.tools = ALL_TOOLS
        self.tool_descriptions = get_tool_descriptions()
        
        # 初始化记忆
        self.memory = ConversationMemory(max_turns=10)
        
    def _build_system_prompt(self) -> str:
        """构建系统提示词"""
        return f"""你是一个智能助手，可以使用工具来帮助用户。

可用工具：
{self.tool_descriptions}

工具选择优先级（重要！请严格遵守）：
1. 用户问技术概念（如 RAG、向量数据库、Embedding、Agent 架构等）→ 优先使用 knowledge_search
2. 用户问实时信息（如今天新闻、最新价格、天气等）→ 使用 web_search
3. 用户要求读取本地文件 → 使用 read_file
4. 用户要求执行命令 → 使用 execute_shell
5. 不需要工具 → 直接回复

回复规则：
1. 如果需要调用工具，请按以下 JSON 格式输出：
   ```json
   {{"tool": "工具名", "args": {{"参数名": "参数值"}}}}
   ```

2. 如果不需要工具，直接回复用户

3. 保持回复简洁、准确、有帮助

4. 如果工具调用失败，向用户说明情况并提供替代方案
"""
    
    def _extract_tool_call(self, text: str) -> Dict[str, Any] | None:
        """
        从 LLM 输出中提取工具调用 JSON
        
        Args:
            text: LLM 输出的文本
            
        Returns:
            工具调用字典或 None
        """
        # 尝试匹配 JSON 代码块
        json_match = re.search(r'```json\s*({.*?})\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        # 尝试匹配独立的 JSON
        json_match = re.search(r'\{[^{}]*"tool"[^{}]*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        return None
    
    def _execute_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        """
        执行工具调用
        
        Args:
            tool_name: 工具名称
            args: 工具参数
            
        Returns:
            工具执行结果
        """
        tool = get_tool_by_name(tool_name)
        if not tool:
            return f"错误：工具 '{tool_name}' 不存在"
        
        try:
            result = tool.invoke(args)
            return str(result)
        except Exception as e:
            return f"错误：工具执行失败 - {str(e)}"
    
    def run(self, user_input: str) -> Dict[str, Any]:
        """
        同步执行 Agent（适用于简单场景）
        
        Args:
            user_input: 用户输入
            
        Returns:
            包含回复和工具调用记录的字典
        """
        # 添加用户消息到记忆
        self.memory.add_user_message(user_input)
        
        # 构建消息列表
        messages = [SystemMessage(content=self._build_system_prompt())]
        messages.extend([
            HumanMessage(content=m["content"]) if m["role"] == "user"
            else AIMessage(content=m["content"])
            for m in self.memory.get_context_messages()
            if m["role"] != "system"
        ])
        
        # 如果有系统摘要，添加到开头
        context = self.memory.get_context_messages()
        if context and context[0]["role"] == "system":
            messages.insert(1, SystemMessage(content=context[0]["content"]))
        
        tool_calls_log = []
        
        for iteration in range(self.max_iterations):
            # 调用 LLM
            response = self.llm.invoke(messages)
            content = response.content.strip()
            
            # 尝试提取工具调用
            tool_call = self._extract_tool_call(content)
            
            if tool_call:
                # 执行工具
                tool_name = tool_call.get("tool")
                tool_args = tool_call.get("args", {})
                
                print(f"🔧 调用工具: {tool_name}({tool_args})")
                
                result = self._execute_tool(tool_name, tool_args)
                tool_calls_log.append({
                    "tool": tool_name,
                    "args": tool_args,
                    "result": result[:200],  # 截断结果用于日志
                    "timestamp": datetime.now().isoformat()
                })
                
                # 将工具结果添加到消息
                messages.append(AIMessage(content=content))
                messages.append(HumanMessage(content=f"工具执行结果：\n{result}\n\n请根据结果回复用户。"))
            else:
                # 没有工具调用，这是最终回复
                self.memory.add_assistant_message(content, tool_calls_log)
                
                return {
                    "response": content,
                    "tool_calls": tool_calls_log,
                    "iterations": iteration + 1
                }
        
        # 达到最大轮数
        fallback = "抱歉，我尝试了多次但未能完成任务。请尝试简化您的问题。"
        self.memory.add_assistant_message(fallback, tool_calls_log)
        
        return {
            "response": fallback,
            "tool_calls": tool_calls_log,
            "iterations": self.max_iterations
        }
    
    async def run_stream(self, user_input: str) -> AsyncGenerator[Dict[str, Any], None]:
        """
        异步流式执行 Agent
        
        Args:
            user_input: 用户输入
            
        Yields:
            包含不同类型事件的字典：
            - {"type": "thinking", "content": "..."}
            - {"type": "tool_call", "tool": "...", "args": {...}}
            - {"type": "tool_result", "tool": "...", "result": "..."}
            - {"type": "token", "content": "..."}
            - {"type": "done", "response": "..."}
        """
        # 添加用户消息到记忆
        self.memory.add_user_message(user_input)
        
        # 构建消息列表
        messages = [SystemMessage(content=self._build_system_prompt())]
        
        context = self.memory.get_context_messages()
        for msg in context:
            if msg["role"] == "system":
                messages.append(SystemMessage(content=msg["content"]))
            elif msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))
        
        tool_calls_log = []
        full_response = ""
        
        for iteration in range(self.max_iterations):
            yield {"type": "thinking", "content": f"正在思考... (第 {iteration + 1} 轮)"}
            
            # 流式调用 LLM
            response_text = ""
            async for chunk in self.llm.astream(messages):
                if chunk.content:
                    response_text += chunk.content
                    # 只在没有工具调用时流式输出 token
                    if not self._extract_tool_call(response_text):
                        yield {"type": "token", "content": chunk.content}
            
            content = response_text.strip()
            
            # 尝试提取工具调用
            tool_call = self._extract_tool_call(content)
            
            if tool_call:
                # 执行工具
                tool_name = tool_call.get("tool")
                tool_args = tool_call.get("args", {})
                
                yield {
                    "type": "tool_call",
                    "tool": tool_name,
                    "args": tool_args
                }
                
                result = self._execute_tool(tool_name, tool_args)
                tool_calls_log.append({
                    "tool": tool_name,
                    "args": tool_args,
                    "result": result[:200],
                    "timestamp": datetime.now().isoformat()
                })
                
                yield {
                    "type": "tool_result",
                    "tool": tool_name,
                    "result": result[:500]  # 截断结果
                }
                
                # 将工具结果添加到消息
                messages.append(AIMessage(content=content))
                messages.append(HumanMessage(content=f"工具执行结果：\n{result}\n\n请根据结果回复用户。"))
            else:
                # 没有工具调用，这是最终回复
                full_response = content
                self.memory.add_assistant_message(content, tool_calls_log)
                
                yield {
                    "type": "done",
                    "response": content,
                    "tool_calls": tool_calls_log,
                    "iterations": iteration + 1
                }
                return
        
        # 达到最大轮数
        fallback = "抱歉，我尝试了多次但未能完成任务。请尝试简化您的问题。"
        self.memory.add_assistant_message(fallback, tool_calls_log)
        
        yield {
            "type": "done",
            "response": fallback,
            "tool_calls": tool_calls_log,
            "iterations": self.max_iterations
        }


# ========== 测试 ==========

if __name__ == "__main__":
    print("=" * 60)
    print("Agent 测试")
    print("=" * 60)
    
    agent = Agent(model_name="qwen3:8b")
    
    # 测试 1: 简单问答
    print("\n测试 1: 简单问答")
    result = agent.run("你好！")
    print(f"回复: {result['response']}")
    
    # 测试 2: 工具调用
    print("\n测试 2: 工具调用")
    result = agent.run("帮我读取 requirements.txt 文件")
    print(f"回复: {result['response'][:200]}...")
    print(f"工具调用: {result['tool_calls']}")
    
    # 测试 3: 多轮对话
    print("\n测试 3: 多轮对话")
    agent.memory.clear()
    result1 = agent.run("我的名字是张三")
    print(f"回复 1: {result1['response']}")
    
    result2 = agent.run("我叫什么名字？")
    print(f"回复 2: {result2['response']}")
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
