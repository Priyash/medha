# Security

Medha runs code and text it did not write: model-written programs, documents, tool outputs. This page describes what is protected and how to report a problem.

## Threat model and protections

| Surface | Risk | Protection |
| --- | --- | --- |
| Model-written code (CAC, `medha/compounding/sandbox.py`) | escape, file or network access, resource exhaustion | allow-list static check (no imports, dunders, `eval`/`exec`/`open`, unknown calls); separate `python -I` process with empty environment and a temporary directory; CPU, memory and file-size limits, recursion limit and timeout; output size cap |
| Untrusted documents and tool output (`medha/agent/quarantine.py`) | prompt injection | stored as quarantined data, never executed as instructions, never consolidated into weights |
| Self-updates (`medha/evolution`, `medha/consolidation`) | poisoned or false knowledge, regressions | label-free triage (contested and untrusted claims are refused); transactional writes with self-test and exact undo; certified slots keep preserved behaviour bit-identical; frozen test suite with rollback |
| Checkpoints (`*.pt`) | arbitrary code via pickle | every `torch.load` uses `weights_only=True` |
| Irreversible tools (`medha/agent/tools.py`) | unwanted actions | owner approval required; sub-agents have depth and step limits and only the tools they are given |
| CI (`.github/workflows`) | script injection, token misuse | read-only `GITHUB_TOKEN`, workflow inputs validated and passed through environment variables, choice-only presets, Dependabot and `pip-audit` |

## Known limits

- The sandbox is a process-level sandbox, not a VM or container. Run CAC experiments with real models on a machine with nothing sensitive on it, or inside a container.
- CPS certificates are exact only for prompts in the preserved bank. Protection of other inputs is statistical.
- Self-hosted GitHub runners execute workflow code on your machine. Use them only with this repository and never for pull requests from forks.

## Reporting

Please report security problems privately through GitHub's "Report a vulnerability" (Security tab) rather than in a public issue.
