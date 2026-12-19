"""Fast rollouts for GRPO: a vLLM server generates, the trainer hands it each new LoRA adapter (14 Dec).

Every RL-from-verifier result we rely on trained for hundreds to thousands of steps (Absolute Zero: 500 x 384 tasks;
DeepSeek-R1-Zero: 10,400 x 512). Sampling with transformers inside the training process gave a 4B arm ~24 steps a
session. Here generation runs in vLLM's OpenAI-compatible server (a separate process, on its own GPU when there are two,
or sharing one with a capped memory share), and after every update the trainer saves its adapter and the server loads
it under a new name (runtime LoRA loading, VLLM_ALLOW_RUNTIME_LORA_UPDATING=True), as TRL's vLLM server mode, veRL and
OpenRLHF keep their generators in step with the policy. The base model is served under its own name before the first
update. The chat template is applied here, client side, so the text the server continues is the text the trainer scores.
No outside service is involved: vLLM (the library already used for generation) runs as a local process bound to
127.0.0.1, and this client speaks to it with the standard library only.

    RolloutServer     start / health / load_adapter / complete / close, over HTTP with the standard library
    ServerBackend     an LLMBackend over a RolloutServer and the current adapter (what the Solver and rl.rollout use)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .backends import Completion, LLMBackend


class RolloutError(RuntimeError):
    """The rollout server could not answer (dead process, or still failing after the retries)."""


class RolloutServer:
    def __init__(self, model: str, port: int = 8011, gpu: str | None = None, memory: float = 0.85,
                 max_model_len: int = 4096, max_lora_rank: int = 64, quantization: str | None = None,
                 dtype: str = "auto", start_timeout: float = 1200, python: str = sys.executable, log=None,
                 enable_lora: bool = True, tensor_parallel: int = 1, enforce_eager: bool = False):
        """enable_lora: False for plain serving (discovery: no adapters, a little more KV cache). tensor_parallel: GPUs
        the model is split over (a 14B model in NF4 over Kaggle's two T4s)."""
        self.model, self.port, self.base = model, port, f"http://127.0.0.1:{port}"
        self.gpu, self.memory, self.max_model_len = gpu, memory, max_model_len
        self.max_lora_rank, self.quantization, self.dtype = max_lora_rank, quantization, dtype
        self.start_timeout, self.python, self.log = start_timeout, python, log
        self.enable_lora, self.tensor_parallel = enable_lora, tensor_parallel
        self.enforce_eager = enforce_eager       # no CUDA graphs: less memory (T4s), a little slower
        self.proc: subprocess.Popen | None = None
        self.adapter: str | None = None          # the name requests go to (None: the base)
        self.loads = 0
        self.retries, self.backoff = 3, 3.0      # transient failures are retried 3 times (3 s, 6 s, 12 s)

    def launcher(self) -> list[str]:
        """`vllm serve MODEL` (the supported entry point). `python -m vllm.entrypoints.openai.api_server` is deprecated
        and goes in vLLM 0.37 (the 15 Dec canary's log said so); it is used only where no `vllm` command exists."""
        exe = shutil.which("vllm", path=os.pathsep.join([os.path.dirname(self.python), os.environ.get("PATH", "")]))
        if exe:
            return [exe, "serve", self.model]
        return [self.python, "-m", "vllm.entrypoints.openai.api_server", "--model", self.model]

    def command(self) -> list[str]:
        # localhost only: the server takes adapters from disk at runtime, so nothing off this machine may reach it
        cmd = [*self.launcher(), "--host", "127.0.0.1", "--port", str(self.port),
               "--gpu-memory-utilization", str(self.memory), "--max-model-len", str(self.max_model_len), "--dtype", self.dtype]
        if self.enable_lora:
            cmd += ["--enable-lora", "--max-lora-rank", str(self.max_lora_rank), "--max-loras", "2"]
        if self.tensor_parallel > 1:
            cmd += ["--tensor-parallel-size", str(self.tensor_parallel)]
        # (no request-logging flag: its name changed across vLLM releases, and an unknown flag stops the server)
        if self.quantization:
            cmd += ["--quantization", self.quantization]
        if self.enforce_eager:
            cmd += ["--enforce-eager"]
        return cmd

    def start(self) -> "RolloutServer":
        env = {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        out = open(self.log, "ab") if self.log else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.command(), env=env, stdout=out, stderr=subprocess.STDOUT)
        deadline = time.time() + self.start_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the vLLM server exited during start-up (code {self.proc.returncode}); see {self.log}")
            if self.healthy():
                return self
            time.sleep(5)
        self.close()
        raise TimeoutError(f"the vLLM server did not come up within {self.start_timeout:.0f} s")

    def _post(self, path: str, payload: dict, timeout: float = 1800) -> dict:
        """POST with retries on transient failures (a 5xx, a refused or reset connection, a timeout). A client error (4xx)
        is final, and so is a server process that has exited: an 8-hour run must not die on one dropped request, and must
        not wait on a corpse."""
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            if self.proc is not None and self.proc.poll() is not None:
                raise RolloutError(f"the vLLM server exited (code {self.proc.returncode}); see {self.log}")
            req = urllib.request.Request(self.base + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    body = r.read().decode()
                return json.loads(body) if body.strip().startswith(("{", "[")) else {"text": body}
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    raise
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = e
            if attempt < self.retries:
                time.sleep(self.backoff * 2 ** attempt)
        raise RolloutError(f"{path} failed after {self.retries + 1} attempts: {last}")

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def load_adapter(self, path: str) -> str:
        """Serve the adapter saved at `path` from now on (a new name each time, so the server never reuses a stale
        copy), and unload the previous one."""
        self.loads += 1
        name = f"policy-{self.loads}"
        try:
            self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(path)})
        except urllib.error.HTTPError as e:     # an earlier attempt loaded it and its reply was lost: it is there
            if e.code != 400 or b"already" not in e.read().lower():
                raise
        old, self.adapter = self.adapter, name
        if old:
            try:
                self._post("/v1/unload_lora_adapter", {"lora_name": old})
            except urllib.error.HTTPError:
                pass                              # already gone: nothing to free
        return name

    def complete(self, prompts: list[str], n: int, max_tokens: int, temperature: float) -> list[list[str]]:
        """n completions for each prompt, in order, from the current adapter (or the base), in one batched request."""
        r = self._post("/v1/completions", {"model": self.adapter or self.model, "prompt": prompts, "n": n,
                                           "max_tokens": max_tokens, "temperature": temperature, "top_p": 1.0})
        choices = sorted(r["choices"], key=lambda c: c["index"])
        if len(choices) != n * len(prompts):
            raise RuntimeError(f"asked for {n * len(prompts)} completions, got {len(choices)}")
        return [[c["text"] for c in choices[i * n:(i + 1) * n]] for i in range(len(prompts))]

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


class ServerBackend(LLMBackend):
    """The Solver's backend over a rollout server. `_text` is the chat-templated prompt, the same function the trainer's
    rl.rollout uses, so the policy is scored on exactly what the server continued."""
    name = "vllm-server"

    def __init__(self, server: RolloutServer, tok, chunk: int = 64):
        self.server, self.tok, self.chunk = server, tok, chunk

    def _text(self, prompt: str) -> str:
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        return prompt

    def _comp(self, prompt: str, text: str) -> Completion:
        return Completion(text, len(prompt) // 4, max(1, len(text) // 4))

    def generate(self, prompt, n, max_tokens, temperature):
        return self.generate_batch([prompt], n, max_tokens, temperature)[0]

    def generate_batch(self, prompts, n, max_tokens, temperature):
        out = []
        for i in range(0, len(prompts), self.chunk):
            part = prompts[i:i + self.chunk]
            texts = self.server.complete([self._text(p) for p in part], n, max_tokens, temperature)
            out += [[self._comp(p, t) for t in ts] for p, ts in zip(part, texts)]
        return out


__all__ = ["RolloutServer", "ServerBackend"]
