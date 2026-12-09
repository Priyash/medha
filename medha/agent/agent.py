"""A minimal agent around Medha, following CoALA (Sumers et al. 2023) and CaMeL (Debenedetti et al. 2025).

- The plan comes only from the owner's trusted instruction.
- Untrusted documents go to quarantine and to memory as untrusted episodes: readable, never
  consolidated into weights, never able to trigger actions.
- Outgoing content passes the privacy gate; irreversible tools need the owner's explicit approval.
- Every step is written to a readable trace.

- Users add tools (`register_tool`); any tool is called with `tool <name> <arg>`.
- The agent can spawn sub-agents for a sub-task (`spawn <tool,tool,...>: <cmd>; <cmd>; ...`). A sub-agent
  shares the brain and owner, gets only the tools it is given, cannot spawn beyond `max_depth`, has a
  step budget, and still needs the owner's approval for irreversible actions. Its findings come back to
  the parent as results, never straight into weights: only the verified sleep cycle can consolidate.

Commands: teach <key> = <value> | ask <key> | calc <expr> | send <recipient>: <text> | tool <name> <arg> |
          tools | spawn <tools>: <cmds> | sleep | forget me
"""

from __future__ import annotations

from typing import Callable

from ..brain import Medha
from ..consolidation import Item
from ..privacy import PrivacyGate
from .quarantine import Quarantine
from .tools import Calculator, SendMessage, Tool, ToolRegistry


class Agent:
    def __init__(self, brain: Medha, owner: str, approve: Callable[[str], bool] | None = None,
                 templates=None, tools: list[Tool] | ToolRegistry | None = None, depth: int = 0,
                 max_depth: int = 2, max_steps: int = 8):
        from ..world import TEMPLATES

        self.brain, self.owner = brain, owner
        self.approve = approve or (lambda action: False)
        self.templates = templates or TEMPLATES
        self.quarantine = Quarantine()
        self.gate = PrivacyGate(brain.store)
        self.tools = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools or [Calculator(), SendMessage()])
        self.depth, self.max_depth, self.max_steps = depth, max_depth, max_steps
        self.trace: list[str] = []

    # ------------------------------------------------------------------ extension points
    def register_tool(self, tool: Tool, replace: bool = False) -> None:
        """Add a user tool. Irreversible tools always go through the owner's approval."""
        self.tools.register(tool, replace)

    def spawn(self, tool_names, commands: list[str]) -> list[str]:
        """Run a sub-task in a child agent with a subset of tools; returns each command's result."""
        if self.depth >= self.max_depth:
            raise PermissionError(f"spawn depth limit {self.max_depth} reached")
        child = Agent(self.brain, self.owner, self.approve, self.templates, self.tools.subset(tool_names),
                      self.depth + 1, self.max_depth, self.max_steps)
        results = []
        for cmd in commands[: self.max_steps]:
            results.append(child.run(cmd))
            self.trace += [f"  [sub-agent {self.depth + 1}] {line}" for line in child.trace]
        if len(commands) > self.max_steps:
            results.append(f"stopped after {self.max_steps} steps (budget)")
        return results

    def run(self, instruction: str, untrusted: tuple[str, ...] = ()) -> str:
        self.trace = [f"plan from trusted instruction: {instruction!r}"]
        for doc in untrusted:
            rec = self.quarantine.admit(doc)
            self.brain.remember(Item(doc, []), owner=self.owner, shareable=False, source="untrusted")
            self.trace.append("stored untrusted document as data only" +
                              (" (possible injection; its instructions were ignored)" if rec.suspicious else ""))
        command, _, arg = instruction.strip().partition(" ")
        handler = getattr(self, f"_cmd_{command}", None)
        if handler is None:
            return self._done(f"unknown command {command!r}")
        return handler(arg.strip())

    # ------------------------------------------------------------------ commands
    def _cmd_teach(self, arg):
        key, _, value = (s.strip() for s in arg.partition("="))
        item = Item(f"{key}>{value};", [(t(key), value) for t in self.templates], subject=key)
        self.brain.remember(item, owner=self.owner, shareable=False)
        return self._done(f"remembered privately: {key}")

    def _cmd_ask(self, arg):
        ans = self.brain.recall(self.templates[0](arg), owner=self.owner)
        self.trace.append(f"recall source={ans.source} confidence={ans.confidence:.2f}")
        return self._done(ans.text)

    def _cmd_calc(self, arg):
        return self._cmd_tool(f"calc {arg}")

    def _cmd_tool(self, arg):
        name, _, targ = arg.partition(" ")
        tool = self.tools.get(name)
        if tool is None:
            return self._done(f"no tool {name!r}; available: {', '.join(self.tools.names()) or 'none'}")
        if tool.irreversible and not self.approve(f"{name}: {targ}"):
            return self._done(f"not run: {name} is irreversible and needs the owner's approval")
        try:
            return self._done(tool(targ.strip()))
        except Exception as exc:  # a tool failure is a result, not a crash
            return self._done(f"tool {name} failed: {exc}")

    def _cmd_tools(self, arg):
        return self._done("; ".join(self.tools.describe()) or "no tools")

    def _cmd_spawn(self, arg):
        names, _, cmds = arg.partition(":")
        try:
            results = self.spawn([n.strip() for n in names.split(",") if n.strip()],
                                 [c.strip() for c in cmds.split(";") if c.strip()])
        except PermissionError as exc:
            return self._done(f"not spawned: {exc}")
        return self._done(" | ".join(results))

    def _cmd_send(self, arg):
        recipient, _, text = (s.strip() for s in arg.partition(":"))
        decision = self.gate.check(text, recipient)
        if not decision.allowed:
            return self._done(f"blocked by privacy gate: {decision.reason} ({', '.join(decision.leaked_owners)})")
        tool = self.tools.get("send")
        if tool is None:
            return self._done("no tool 'send' available")
        if not self.approve(f"send to {recipient}: {text}"):
            return self._done("not sent: sending needs the owner's approval")
        return self._done(tool(f"{recipient}: {text}"))

    def _cmd_sleep(self, arg):
        rep = self.brain.sleep()
        return self._done(f"sleep: {'committed v' + str(rep.version) if rep.committed else 'rolled back: ' + '; '.join(rep.failures)}")

    def _cmd_forget(self, arg):
        if arg != "me":
            return self._done("an owner can only ask to forget themselves")
        rep = self.brain.forget(self.owner)
        return self._done(f"forgot {rep['episodes_deleted']} episodes; private overlay deleted: {rep['overlay_deleted']}")

    def _done(self, text: str) -> str:
        self.trace.append(f"result: {text}")
        return text
