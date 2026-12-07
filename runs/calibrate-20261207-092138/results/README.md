# Results

All runs use the continual fact-writing benchmark (`medha/experiments/fact_stream.py`) on the 1.2M-parameter test-bench cortex (`base_world.pt`, not committed; recreate it with `scripts/pretrain_world.py`). Each folder holds one JSON file per method and seed, a `summary.md` and a figure.

| Folder | What it shows |
| --- | --- |
| `final/` | **Headline.** 100 sequential writes. The old-knowledge probes are held out of every method's anchor and bank. Final Medha recipe and best baseline: 6 seeds; other baselines: 3. |
| `paraphrase_B100/` | Facts written in 2 question forms, then asked in an unseen 3rd form (first CPS version, without the two-position address). |
| `fact_stream_B100/` | Ablations at 100 writes: CPS without conjunctive gates (`*-nonconj`), with conjunctive gates but one-position addresses and 6 siblings (`*-v1`), and the baselines. |
| `fixed_steps_check/` | Fairness check: the best baseline with a fixed 20-step budget gives the same result as with train-until-learned. |
| `fact_stream_protocolA/` | The first head-to-head (40 writes, probes inside the anchor). Includes the first Medha recipe (`medha-v0`: dream into TF-IDF slots with weakest-first replay), which lost to LoRA + replay. |

Tuning note: the final CPS settings (two-position address, 48 sibling copies) were tuned on seeds 1–2 and 99. Seeds 3–5 were never used for tuning. On those three seeds alone: Medha keeps 0.999 of facts and 0.971 of held-out old knowledge; LoRA + replay keeps 0.661 and 0.171.
