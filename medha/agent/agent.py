"""A minimal agent around Medha, following CoALA (Sumers et al. 2023) and CaMeL (Debenedetti et al. 2025).

- The plan comes only from the owner's trusted instruction.
- Untrusted documents go to quarantine and to memory as untrusted episodes: readable, never
  consolidated into weights, never able to trigger actions.
- Outgoing content passes the privacy gate; irreversible tools need the owner's explicit approval.
- Every step is written to a readable trace.

Commands: teach <key> = <value> | ask <key> | calc <expr> | send <recipient>: <text> | sleep | forget me
"""

from __future__ import annotations

from typing import Callable

from ..brain import Medha
from ..consolidation import Item
from ..privacy import PrivacyGate
from .quarantine import Quarantine
from .tools import Calculator, SendMessage, Tool


class Agent:
    def __init__(self, brain: Medha, owner: str, approve: Callable[[str], bool] | None = None,
                 templates=None, tools: list[Tool] | None = None):
        from ..world import TEMPLATES

        self.brain, self.owner = brain, owner
        self.approve = approve or (lambda action: False)
        self.templates = templates or TEMPLATES
        self.quarantine = Quarantine()
        self.gate = PrivacyGate(brain.store)
        self.tools = {t.name: t for t in (tools or [Calculator(), SendMessage()])}
        self.trace: list[str] = []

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
        item = Item(f"{key}>{value};", [(t(key), value) for t in self.templates])
        self.brain.remember(item, owner=self.owner, shareable=False)
        return self._done(f"remembered privately: {key}")

    def _cmd_ask(self, arg):
        ans = self.brain.recall(self.templates[0](arg), owner=self.owner)
        self.trace.append(f"recall source={ans.source} confidence={ans.confidence:.2f}")
        return self._done(ans.text)

    def _cmd_calc(self, arg):
        return self._done(self.tools["calc"](arg))

    def _cmd_send(self, arg):
        recipient, _, text = (s.strip() for s in arg.partition(":"))
        decision = self.gate.check(text, recipient)
        if not decision.allowed:
            return self._done(f"blocked by privacy gate: {decision.reason} ({', '.join(decision.leaked_owners)})")
        if not self.approve(f"send to {recipient}: {text}"):
            return self._done("not sent: sending needs the owner's approval")
        return self._done(self.tools["send"](f"{recipient}: {text}"))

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
