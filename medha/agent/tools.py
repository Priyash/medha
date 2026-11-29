"""Tools the agent may call. Each declares whether it is irreversible (and so needs owner approval).

Users add their own tools: wrap any function in FunctionTool and register it with the agent.
"""

from __future__ import annotations

import ast
import operator
import re
from abc import ABC, abstractmethod
from typing import Callable


class Tool(ABC):
    name: str
    description: str = ""
    irreversible: bool = False

    @abstractmethod
    def __call__(self, arg: str) -> str:
        ...


class Calculator(Tool):
    """Arithmetic only: parsed as an expression tree, never executed as code."""

    name = "calc"
    _ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}

    def __call__(self, arg: str) -> str:
        def ev(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in self._ops:
                return self._ops[type(node.op)](ev(node.left), ev(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in self._ops:
                return self._ops[type(node.op)](ev(node.operand))
            raise ValueError("only arithmetic is allowed")

        return str(ev(ast.parse(arg, mode="eval").body))


class SendMessage(Tool):
    """Sends a message on the owner's behalf: irreversible, so it always needs approval."""

    name = "send"
    irreversible = True

    def __init__(self, outbox: list | None = None):
        self.outbox = outbox if outbox is not None else []

    def __call__(self, arg: str) -> str:
        self.outbox.append(arg)
        return "sent"


class FunctionTool(Tool):
    """Any user function as a tool: FunctionTool("weather", get_weather, "today's weather for a city")."""

    def __init__(self, name: str, fn: Callable[[str], str], description: str = "", irreversible: bool = False):
        self.name, self.fn, self.description, self.irreversible = name, fn, description, irreversible

    def __call__(self, arg: str) -> str:
        return str(self.fn(arg))


class ToolRegistry:
    """The tools one agent may use. Names are simple identifiers; replacing a tool must be explicit."""

    _NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

    def __init__(self, tools=()):
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, tool: Tool, replace: bool = False) -> None:
        if not self._NAME.match(tool.name):
            raise ValueError(f"tool name {tool.name!r} must be lowercase letters, digits or _")
        if tool.name in self._tools and not replace:
            raise ValueError(f"a tool named {tool.name!r} already exists (pass replace=True to replace it)")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def subset(self, names) -> "ToolRegistry":
        return ToolRegistry([self._tools[n] for n in names if n in self._tools])

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> list[str]:
        return [f"{t.name}{' (irreversible)' if t.irreversible else ''}: {t.description}" for t in self._tools.values()]
