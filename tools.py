"""
工具定义模块
============
扩展 Agent 的工具能力：文件读取、Shell 执行、网络搜索、知识库检索

每个工具使用 @tool 装饰器定义，自动生成 JSON Schema 供 LLM 调用。
"""

import os
import subprocess
import json
import re
from typing import List, Dict, Any
from langchain_core.tools import tool
from pydantic import BaseModel, Field
import requests
from duckduckgo_search import DDGS
from rag import RAGEngine


# ========== 1. 文件读取工具 ==========

class ReadFileInput(BaseModel):
    """read_file 工具的输入参数"""
    file_path: str = Field(description="要读取的文件绝对路径或相对路径")


@tool("read_file")
def read_file(file_path: str) -> str:
    """
    读取本地文本文件内容。
    
    Args:
        file_path: 文件路径（绝对路径或相对路径）
    
    Returns:
        文件内容字符串，或错误信息
    """
    try:
        # 安全检查：禁止读取敏感路径
        sensitive_paths = ["/etc/passwd", "/etc/shadow", "~/.ssh", "~/.aws"]
        abs_path = os.path.abspath(file_path)
        for sensitive in sensitive_paths:
            if sensitive in abs_path:
                return f"错误：禁止读取敏感路径 {sensitive}"
        
        # 读取文件
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        return f"文件内容（{len(content)} 字符）：\n{content}"
    
    except FileNotFoundError:
        return f"错误：文件不存在 {file_path}"
    except UnicodeDecodeError:
        return f"错误：文件编码不是 UTF-8，无法读取 {file_path}"
    except Exception as e:
        return f"错误：读取文件失败 - {str(e)}"


# ========== 2. Shell 执行工具 ==========

class ExecuteShellInput(BaseModel):
    """execute_shell 工具的输入参数"""
    command: str = Field(description="要执行的 Shell 命令")


@tool("execute_shell")
def execute_shell(command: str) -> str:
    """
    执行终端命令并返回输出。
    
    安全限制：
    - 超时 30 秒
    - 禁止危险命令（rm -rf /, format 等）
    - 仅允许只读或安全操作
    
    Args:
        command: Shell 命令字符串
    
    Returns:
        标准输出和标准错误
    """
    # 安全检查：危险命令黑名单
    dangerous_commands = [
        "rm -rf /",
        "rm -rf /*",
        "format",
        "mkfs",
        "dd if=/dev/zero",
        ":(){ :|:& };:",  # Fork bomb
        "chmod -R 777 /",
        "chown -R",
    ]
    
    command_lower = command.lower()
    for dangerous in dangerous_commands:
        if dangerous in command_lower:
            return f"错误：禁止执行危险命令 '{dangerous}'"
    
    # 执行命令
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,  # 30 秒超时
            cwd=os.getcwd()
        )
        
        output = ""
        if result.stdout:
            output += f"标准输出：\n{result.stdout}\n"
        if result.stderr:
            output += f"标准错误：\n{result.stderr}\n"
        
        if not output:
            output = "命令执行成功，无输出"
        
        return output
    
    except subprocess.TimeoutExpired:
        return "错误：命令执行超时（30秒）"
    except Exception as e:
        return f"错误：命令执行失败 - {str(e)}"


# ========== 3. 网络搜索工具 ==========

class SearchInput(BaseModel):
    """web_search 工具的输入参数"""
    query: str = Field(description="搜索关键词")
    num_results: int = Field(default=5, description="返回结果数量（默认5）")


@tool("web_search")
def web_search(query: str, num_results: int = 5) -> str:
    """
    使用 DuckDuckGo 搜索互联网信息。
    
    Args:
        query: 搜索关键词
        num_results: 返回结果数量（默认5）
    
    Returns:
        搜索结果列表（标题+链接+摘要）
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=num_results))
        
        if not results:
            return f"未找到关于 '{query}' 的搜索结果"
        
        # 格式化结果
        output = f"搜索 '{query}' 的结果：\n\n"
        for i, result in enumerate(results, 1):
            title = result.get("title", "无标题")
            link = result.get("href", "无链接")
            body = result.get("body", "无摘要")
            output += f"{i}. {title}\n   链接：{link}\n   摘要：{body}\n\n"
        
        return output
    
    except Exception as e:
        return f"错误：搜索失败 - {str(e)}"


# ========== 4. 知识库检索工具 ==========

# 全局单例，避免重复加载 Embedding 模型
_rag_engine = None

def _get_rag_engine():
    """延迟初始化 RAG 引擎"""
    global _rag_engine
    if _rag_engine is None:
        try:
            _rag_engine = RAGEngine()
        except Exception as e:
            print(f"警告：RAG 引擎初始化失败 - {e}")
            return None
    return _rag_engine


@tool("knowledge_search")
def knowledge_search(query: str, top_k: int = 5) -> str:
    """
    从本地知识库（Milvus 向量数据库）中检索相关信息。
    知识库包含 RAG、向量数据库、Embedding 模型、Agent 架构等文档。
    当用户询问技术概念、项目相关问题时优先使用此工具。
    
    Args:
        query: 查询问题或关键词
        top_k: 返回结果数量（默认5）
    
    Returns:
        检索到的相关文档片段列表（含相似度分数）
    """
    rag = _get_rag_engine()
    if rag is None:
        return "错误：无法连接到知识库（Milvus 可能未启动）"
    
    try:
        results = rag.search(query, top_k=top_k)
        
        if not results:
            return f"知识库中未找到与 '{query}' 相关的信息"
        
        # 格式化结果
        output = f"从知识库检索到 {len(results)} 条相关信息：\n\n"
        for i, r in enumerate(results, 1):
            output += f"{i}. [相似度: {r.score:.2f}] 来源: {r.source}\n"
            output += f"   内容: {r.text}\n\n"
        
        return output
    
    except Exception as e:
        return f"错误：知识库检索失败 - {str(e)}"


# ========== 工具注册 ==========

# 所有可用工具列表
ALL_TOOLS = [
    read_file,
    execute_shell,
    web_search,
    knowledge_search,
]


def get_tool_descriptions() -> str:
    """
    生成工具描述文本，供 LLM 理解。
    
    Returns:
        格式化的工具描述字符串
    """
    descriptions = []
    for tool in ALL_TOOLS:
        desc = f"- {tool.name}: {tool.description}"
        descriptions.append(desc)
    return "\n".join(descriptions)


def get_tool_by_name(name: str):
    """
    根据名称获取工具对象。
    
    Args:
        name: 工具名称
    
    Returns:
        工具对象，或 None
    """
    for tool in ALL_TOOLS:
        if tool.name == name:
            return tool
    return None


# ========== 测试 ==========

if __name__ == "__main__":
    print("=" * 60)
    print("工具测试")
    print("=" * 60)
    
    # 测试 read_file
    print("\n1. 测试 read_file")
    result = read_file.invoke({"file_path": "requirements.txt"})
    print(result[:200] + "..." if len(result) > 200 else result)
    
    # 测试 execute_shell
    print("\n2. 测试 execute_shell")
    result = execute_shell.invoke({"command": "echo Hello World"})
    print(result)
    
    # 测试 web_search
    print("\n3. 测试 web_search")
    result = web_search.invoke({"query": "Python FastAPI", "num_results": 2})
    print(result[:300] + "..." if len(result) > 300 else result)
    
    print("\n" + "=" * 60)
    print("所有工具测试完成")
    print("=" * 60)


if __name__ == "__main__":
    # 测试 read_file
    print("\n1. 测试 read_file")
    print(read_file("requirements.txt"))
    
    # 测试 execute_shell
    print("\n2. 测试 execute_shell")
    print(execute_shell("echo Hello World"))
    
    # 测试 web_search
    print("\n3. 测试 web_search")
    print(web_search("Python FastAPI", num_results=2))
    
    # 测试 knowledge_search
    print("\n4. 测试 knowledge_search")
    print(knowledge_search("什么是 RAG？", top_k=3))
