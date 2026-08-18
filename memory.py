"""
对话记忆管理模块
================
实现多轮对话的上下文追踪，支持：
- 滑动窗口：保留最近 N 轮对话
- 摘要压缩：超出窗口时生成历史摘要
"""

from typing import List, Dict, Any
from datetime import datetime
import json


class ConversationMemory:
    """对话记忆管理器"""
    
    def __init__(self, max_turns: int = 10):
        """
        初始化记忆管理器
        
        Args:
            max_turns: 最大保留对话轮数（默认10轮）
        """
        self.max_turns = max_turns
        self.messages: List[Dict[str, Any]] = []
        self.summary: str = ""
        
    def add_user_message(self, content: str):
        """
        添加用户消息
        
        Args:
            content: 用户输入内容
        """
        self.messages.append({
            "role": "user",
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        self._check_and_compress()
        
    def add_assistant_message(self, content: str, tool_calls: List[Dict] = None):
        """
        添加助手回复
        
        Args:
            content: 助手回复内容
            tool_calls: 工具调用记录（可选）
        """
        message = {
            "role": "assistant",
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        self.messages.append(message)
        self._check_and_compress()
        
    def _check_and_compress(self):
        """检查消息数量，超出限制时进行压缩"""
        # 计算对话轮数（用户+助手算一轮）
        turns = len([m for m in self.messages if m["role"] == "user"])
        
        if turns > self.max_turns:
            self._compress_old_messages()
            
    def _compress_old_messages(self):
        """压缩旧消息为摘要"""
        # 保留最近 max_turns 轮对话
        user_messages = [m for m in self.messages if m["role"] == "user"]
        
        if len(user_messages) > self.max_turns:
            # 找到需要保留的起始位置
            keep_from_index = len(self.messages) - (self.max_turns * 2)
            old_messages = self.messages[:keep_from_index]
            self.messages = self.messages[keep_from_index:]
            
            # 生成摘要
            if old_messages:
                summary_parts = []
                for msg in old_messages[:10]:  # 最多取前10条生成摘要
                    summary_parts.append(f"{msg['role']}: {msg['content'][:50]}...")
                
                new_summary = "\n".join(summary_parts)
                if self.summary:
                    self.summary = f"{self.summary}\n\n[更早的历史]\n{new_summary}"
                else:
                    self.summary = f"[历史对话摘要]\n{new_summary}"
                    
    def get_context_messages(self) -> List[Dict[str, str]]:
        """
        获取用于 LLM 的上下文消息列表
        
        Returns:
            格式化的消息列表（包含摘要和最近对话）
        """
        context = []
        
        # 如果有历史摘要，先添加
        if self.summary:
            context.append({
                "role": "system",
                "content": f"以下是之前的对话摘要：\n{self.summary}"
            })
        
        # 添加最近的消息
        for msg in self.messages:
            context.append({
                "role": msg["role"],
                "content": msg["content"]
            })
            
        return context
        
    def get_history(self) -> List[Dict[str, Any]]:
        """
        获取完整的对话历史（包含元数据）
        
        Returns:
            完整的消息列表
        """
        return self.messages.copy()
        
    def clear(self):
        """清空所有对话历史"""
        self.messages = []
        self.summary = ""
        
    def get_stats(self) -> Dict[str, Any]:
        """
        获取记忆统计信息
        
        Returns:
            统计字典
        """
        return {
            "total_messages": len(self.messages),
            "user_messages": len([m for m in self.messages if m["role"] == "user"]),
            "assistant_messages": len([m for m in self.messages if m["role"] == "assistant"]),
            "has_summary": bool(self.summary),
            "max_turns": self.max_turns
        }
