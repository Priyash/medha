"""Tools the agent may call. Each declares whether it is irreversible (and so needs owner approval)."""

from __future__ import annotations

import ast
import operator
from abc import ABC, abstractmethod


class Tool(ABC):
    name: str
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
