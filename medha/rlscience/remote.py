"""Backends for the RL-science runs that the rest of the repository does not have: any OpenAI-compatible server.

    RemoteServer   rollout_server.RolloutServer pointed at a server someone else started (vLLM, mlx_lm.server, ...): no
                   process is launched; a server that refuses batched prompts or n > 1 (mlx_lm.server) is asked one
                   completion at a time instead, and the mode is remembered
    server_backend rollout_server.ServerBackend over it, so the chat template is applied client side as everywhere else
"""

from __future__ import annotations

import urllib.error

from ..core.rollout_server import RolloutError, RolloutServer, ServerBackend


class RemoteServer(RolloutServer):
    def __init__(self, url: str, model: str, served: str | None = None, top_p: float = 1.0, timeout: float = 1800):
        super().__init__(model)
        base = url.rstrip("/")
        self.base = base[:-3] if base.endswith("/v1") else base
        self.adapter = served                   # the name requests go to (a LoRA adapter the server has loaded)
        self.top_p, self.timeout = top_p, timeout
        self.batched: bool | None = None        # None: not yet known

    def start(self) -> "RemoteServer":
        if not self.healthy():
            try:                                # some servers have no /health: one tiny request decides
                self._one("ping", 1, 0.0)
            except Exception as e:  # noqa: BLE001
                raise RolloutError(f"no OpenAI-compatible server answers at {self.base}: {e}") from e
        return self

    def _one(self, prompt: str, max_tokens: int, temperature: float) -> str:
        r = self._post("/v1/completions", {"model": self.adapter or self.model, "prompt": prompt, "max_tokens": max_tokens,
                                           "temperature": temperature, "top_p": self.top_p}, timeout=self.timeout)
        return r["choices"][0]["text"]

    def complete(self, prompts, n, max_tokens, temperature):
        if self.batched is not False:
            retries = self.retries
            if self.batched is None:
                self.retries = 0                # the probe: a server that cannot batch should not cost three back-offs
            try:
                r = self._post("/v1/completions", {"model": self.adapter or self.model, "prompt": prompts, "n": n,
                                                   "max_tokens": max_tokens, "temperature": temperature,
                                                   "top_p": self.top_p}, timeout=self.timeout)
                choices = sorted(r["choices"], key=lambda c: c["index"])
                if len(choices) == n * len(prompts):
                    self.batched = True
                    return [[c["text"] for c in choices[i * n:(i + 1) * n]] for i in range(len(prompts))]
            except (urllib.error.HTTPError, RolloutError, KeyError, TypeError):
                if self.batched:                # it worked before: this is a real failure
                    raise
            finally:
                self.retries = retries
            self.batched = False
        return [[self._one(p, max_tokens, temperature) for _ in range(n)] for p in prompts]

    def close(self) -> None:                    # not ours to stop
        self.proc = None


def server_backend(url: str, model: str, tokenizer: str | None = None, served: str | None = None,
                   top_p: float = 1.0, chunk: int = 16) -> ServerBackend:
    """A ServerBackend on a running server; `tokenizer` (default `model`) supplies the chat template."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer or model)
    return ServerBackend(RemoteServer(url, model, served, top_p).start(), tok, chunk=chunk)


__all__ = ["RemoteServer", "server_backend"]
