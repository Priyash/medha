"""Put Medha's memory layer and sleep cycle on a pretrained base model (run on your Mac or a GPU).

1. Retrofit: insert a zero-initialised sparse memory layer into the frozen base and train only that
   layer on ordinary text (with load balancing), recording which slots ordinary text uses.
2. Smoke test: write new facts one at a time by dream distillation and measure what is kept,
   and how much the model drifts on held-out text.

    python scripts/retrofit_base.py --base gemma4-e2b --corpus data/corpus.txt --steps 2000
    python scripts/retrofit_base.py --base qwen3-1.7b --device mps --steps 500   # quick check

`--corpus` is a UTF-8 text file, one passage per line (mix English with Indian-language text).
Without it a small built-in sample is used, which is only enough to check that everything runs.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from medha.config import WriteConfig  # noqa: E402
from medha.consolidation import Item, Writer  # noqa: E402
from medha.cortex.pretrained import BASES, PretrainedCortex  # noqa: E402
from medha.inference import Decoder  # noqa: E402
from medha.training import Pretrainer  # noqa: E402
from medha.utils import (  # noqa: E402
    model_batch,
    per_sample_loss,
    pick_device,
    pick_dtype,
)

SAMPLE = [
    "The Ganga rises at Gangotri in the Himalaya and flows into the Bay of Bengal.",
    "Rabindranath Tagore received the Nobel Prize in Literature in 1913 for Gitanjali.",
    "Aryabhata wrote the Aryabhatiya in 499 CE, describing a rotating Earth.",
    "রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার পান।",
    "गंगा नदी गंगोत्री से निकलती है और बंगाल की खाड़ी में मिलती है।",
    "The Konark Sun Temple in Odisha was built in the thirteenth century.",
    "Hyderabad was founded by Muhammad Quli Qutb Shah in 1591.",
    "Panini's Ashtadhyayi describes Sanskrit grammar in about four thousand rules.",
]

NAMES = ["Virel", "Tasmok", "Orunde", "Kelvash", "Pramit", "Zorvani", "Ilsheth", "Moradin", "Quenat", "Bhuvar",
         "Saltrin", "Davenor", "Ekhara", "Nimbrel", "Yashtor", "Fendrik", "Ulvana", "Corthis", "Merivan", "Ostrel"]


def new_facts(n: int, rng: random.Random) -> list[Item]:
    """Invented facts the base cannot already know, phrased in natural language."""
    items = []
    for name in rng.sample(NAMES, n):
        code = str(rng.randint(1000, 9999))
        items.append(Item(f"Fact: the access code of {name} is {code}.",
                          [(f"Question: What is the access code of {name}? Answer:", f" {code}"),
                           (f"The access code of {name} is", f" {code}")]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="gemma4-e2b", help=f"one of {list(BASES)} or a Hugging Face id")
    ap.add_argument("--device", default=None)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--slots", type=int, default=16384)
    ap.add_argument("--facts", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--out", default="results/retrofit")
    args = ap.parse_args()
    device = pick_device(args.device)
    model_id = BASES[args.base].model_id if args.base in BASES else args.base
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.base == "tiny-random":  # offline check of the whole pipeline with a random 4-layer model
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
        from test_pretrained_backbone import ByteHF, tiny_qwen

        from medha.cortex.pretrained import HFTokenizer, PretrainedConfig

        model = PretrainedCortex(tiny_qwen(), HFTokenizer(ByteHF()),
                                 PretrainedConfig(model_id="tiny-random", mem_slots=args.slots, max_len=args.max_len))
    else:
        model = PretrainedCortex.from_pretrained(model_id, device=device, mem_slots=args.slots, max_len=args.max_len,
                                                 dtype=pick_dtype(device))
    print(f"{model_id}: {model.base_params() / 1e9:.2f}B frozen, memory layer "
          f"{sum(p.numel() for p in model.mem.parameters()) / 1e6:.1f}M after decoder layer {model.mem_index}", flush=True)

    lines = [ln.strip() for ln in open(args.corpus, encoding="utf-8")] if args.corpus else SAMPLE
    lines = [ln for ln in lines if ln]
    random.Random(0).shuffle(lines)
    held_out, train = lines[: max(2, len(lines) // 20)], lines[max(2, len(lines) // 20):] or lines

    def sampler(rng, n):
        return [("", rng.choice(train)) for _ in range(n)]

    def text_loss():
        with torch.no_grad():
            return float(per_sample_loss(model(model_batch(model, [("", t) for t in held_out]).inp),
                                         *_targets(model, held_out)).mean())

    base_loss = text_loss()
    t0 = time.time()
    Pretrainer(model, sampler, batch=args.batch, lr=1e-3, warmup=50).run(args.steps, log_every=50)
    usage = model.mem.usage()
    print(f"retrofit done in {time.time() - t0:.0f}s; held-out loss {base_loss:.3f} -> {text_loss():.3f}; slots {usage}", flush=True)
    model.save(out / "memory.pt", base=model_id, slot_usage=usage)

    rng = random.Random(1)
    items = new_facts(args.facts, rng)
    background = [("", t) for t in held_out]
    writer = Writer.build(WriteConfig(objective="dream", target="sparse", steps=20, replay="weakest", anchor_batch=4,
                                      max_new=8, samples_per_query=1), model, background=background)
    reader, curve = Decoder(model), []
    for i, item in enumerate(items):
        writer.write(model, [item], replay_pool=items[:i], rng=rng)
        recall = sum(reader.evaluate(x.queries) for x in items[: i + 1]) / (i + 1)
        curve.append({"writes": i + 1, "recall_all": recall, "held_out_loss": text_loss()})
        print(curve[-1], flush=True)
    (out / "smoke.json").write_text(json.dumps({"base": model_id, "base_loss": base_loss, "curve": curve}, indent=1))


def _targets(model, texts):
    b = model_batch(model, [("", t) for t in texts])
    return b.tgt, b.mask


if __name__ == "__main__":
    main()
