"""Prove the leads on a real pretrained model: the scale validation ladder (docs/VALIDATION_AT_SCALE.md).

    python scripts/run/validate_at_scale.py --model qwen3-4b --bench facts --arms cps lora-replay --seeds 0 1 2
    python scripts/run/validate_at_scale.py --model gemma4-e4b --bench evolve --seeds 0 1 2
    python scripts/run/validate_at_scale.py --model tiny-random --bench facts --writes 5     # offline plumbing check
Benches: facts (CPS retention vs LoRA+replay), evolve (CSE vs consolidate-everything). CAC has its own runner
(scripts/run/cac_gate.py, scripts/run/run_cac.py). Results: results/scale/<model>/<bench>__<arm>__s<seed>.json
"""

import argparse
import gc
import json
import statistics as st
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.cortex.pretrained import BASES, PretrainedConfig, PretrainedCortex  # noqa: E402
from medha.cortex.pretrained.registry import open_model  # noqa: E402
from medha.experiments.pretrained_stream import PretrainedScaleBench  # noqa: E402
from medha.utils import pick_device, pick_dtype  # noqa: E402

MODELS = {k: v.model_id for k, v in BASES.items()}


def loader(model: str, device: str, dtype: str | None, max_len: int):
    if model == "tiny-random":  # offline plumbing check with a random 4-layer model and a byte tokenizer
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
        from test_pretrained_backbone import ByteHF, tiny_qwen

        from medha.cortex.pretrained import HFTokenizer

        return lambda: PretrainedCortex(tiny_qwen(), HFTokenizer(ByteHF()),
                                        PretrainedConfig(model_id="tiny-random", mem_slots=256, mem_topk=4, max_len=96))
    model_id = open_model(model).model_id     # refuses anything not registered with an open licence
    return lambda: PretrainedCortex.from_pretrained(model_id, device=device, mem_slots=1024, max_len=max_len,
                                                    dtype=dtype or pick_dtype(device))


def summary(folder: Path) -> str:
    rows = {}
    for f in sorted(folder.glob("*__*__s*.json")):
        r = json.loads(f.read_text())
        rows.setdefault((r["bench"], r["arm"]), []).append(r["final"])
    first = next(iter(rows.values()))[0] if rows else {}
    keys = [k for k, v in first.items() if k != "seconds" and isinstance(v, (int, float)) and not isinstance(v, bool)]
    out = ["| Bench | Arm | Seeds | " + " | ".join(keys) + " |"] if rows else []
    if rows:
        out.append("|" + " --- |" * (3 + len(keys)))
        for (bench, arm), finals in rows.items():
            cells = []
            for k in keys:
                vals = [f.get(k) for f in finals if isinstance(f.get(k), (int, float)) and f.get(k) == f.get(k)]
                cells.append(f"{st.mean(vals):.3f}" if vals else "n/a")
            out.append(f"| {bench} | {arm} | {len(finals)} | " + " | ".join(cells) + " |")
    out += write_diagnostics(folder)
    text = "\n".join(out) + "\n"
    (folder / "summary.md").write_text(text)
    return text


def write_diagnostics(folder: Path) -> list[str]:
    """Facts bench: the same-way base, the chosen LoRA learning rate, and every write that did not take."""
    out = []
    for f in sorted(folder.glob("facts__*__s*.json")):
        r = json.loads(f.read_text())
        if not r.get("writes"):
            continue
        n = r.get("notes", {})
        head = (f"- **{r['arm']} s{r['seed']}**: base held-out {n.get('base_known_held_out', float('nan')):.3f}, "
                f"bank {n.get('base_known_bank', float('nan')):.3f}")
        if "lora" in n:
            head += f"; learning rate {n['lora']['lr']}"
        bad = [w for w in r["writes"] if not w.get("learned")]
        out.append(head + f"; writes that did not take: {len(bad)}/{len(r['writes'])}")
        for w in bad:
            stats = ", ".join(f"{k} {w[k]:.3g}" if isinstance(w[k], float) else f"{k} {w[k]}"
                              for k in ("offsets_wrong", "slots_added", "conditional", "subject_gate", "keys_rejected",
                                        "offsets_uncovered", "first_uncovered", "steps", "loss_first", "loss_last")
                              if k in w)
            out.append(f"  - #{w['write']} {w['fact']!r}: taught phrasings {w['phrasings']}, new phrasing "
                       f"{w.get('new_phrasing', 'n/a')}, answer tokens "
                       f"{w['answer_tokens']}, subject tokens {w['subject_tokens']}; {stats}")
    return (["", "## Write diagnostics", *out]) if out else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b", help=f"{sorted(MODELS)} or any Hugging Face id, or tiny-random")
    ap.add_argument("--bench", default="facts", choices=["facts", "evolve", "autonomy"])
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--writes", type=int, default=100)
    ap.add_argument("--budget", type=int, default=60, help="evolve / autonomy: write budget (per cycle)")
    ap.add_argument("--cycles", type=int, default=10, help="autonomy: unattended cycles")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--cps-context", type=int, default=None,
                    help="positions joined into one CPS address (default 2: this + previous token; 1: this only)")
    ap.add_argument("--edit-layer", type=int, default=None,
                    help="certified subject edits (arm edit): the MLP layer edited (default: a quarter of the depth)")
    ap.add_argument("--cps-key", default=None, choices=["answer", "subject"],
                    help="where CPS keys a memory's gate: the answer start (default) or the subject's last token")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = pick_device(args.device)
    out = Path(args.out or f"results/scale/{args.model.replace('/', '_')}")
    bench = PretrainedScaleBench(loader(args.model, device, args.dtype, args.max_len), args.model,
                                 n_writes=args.writes, eval_every=max(1, args.writes // 10), out=out,
                                 cps={k: v for k, v in {"cps_context": args.cps_context,
                                                        "cps_key": args.cps_key}.items() if v} or None,
                                 edit={"layer": args.edit_layer} if args.edit_layer is not None else None)
    default_arms = {"facts": list(PretrainedScaleBench.ARMS), "evolve": ["evolve", "stream"],
                    "autonomy": list(PretrainedScaleBench.AUTONOMY_ARMS)}
    run = {"facts": bench.facts,
           "evolve": lambda a, s: bench.evolve(a, s, args.budget),
           "autonomy": lambda a, s: bench.autonomy(a, s, args.cycles, args.budget)}[args.bench]
    for seed in args.seeds:
        for arm in args.arms or default_arms[args.bench]:
            run(arm, seed)
            # each run loads its own model; free the last one before the next loads. Hooks make reference
            # cycles, so without a collection two 8 GB models can meet in host RAM: on Colab's T4 machine
            # (~12.7 GB) the second load was killed (exit -9, 12 Dec facts-edit).
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(summary(out))


if __name__ == "__main__":
    main()
