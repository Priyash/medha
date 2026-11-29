"""The agent loop: trusted planning, quarantined input, user-added tools, sub-agents, privacy gate,
approvals, readable trace.

    agent.py        Agent: commands, tool calls, spawning sub-agents (depth and step limits)
    tools.py        Tool, FunctionTool (wrap any user function), ToolRegistry, built-in Calculator and SendMessage
    quarantine.py   untrusted content is stored as data, never obeyed
"""

from .agent import Agent
from .quarantine import Quarantine, QuarantineRecord
from .tools import Calculator, FunctionTool, SendMessage, Tool, ToolRegistry

__all__ = ["Agent", "Quarantine", "QuarantineRecord", "Tool", "FunctionTool", "ToolRegistry", "Calculator",
           "SendMessage"]
