# GPU runs on Kaggle first, then Colab

`.github/workflows/gpu-run.yml` runs a rung on **Kaggle's free T4s**. It uses **Colab's prepaid
compute units** only when Kaggle can't take the run. Both are driven exactly the way the Mochizuki
pipeline already drives them, on the same accounts.

## One-time setup: copy three secrets from mochizuki

GitHub secrets belong to one repository, so Medha can't read the ones in `Priyash/mochizuki`. Add the
same values to `Priyash/medha` under Settings → Secrets and variables → Actions. From the Mac with the
GitHub CLI signed in:

```bash
gh secret set KAGGLE_USERNAME  -R Priyash/medha --body priyash11
gh secret set KAGGLE_API_TOKEN -R Priyash/medha            # paste the Kaggle token at the prompt
gh secret set COLAB_ADC_JSON   -R Priyash/medha < ~/.config/gcloud/application_default_credentials.json
```

The last file is the Google sign-in that Mochizuki's `COLAB_ADC_JSON` came from (`docs/colab.md` there).
If it is no longer on the Mac, make it again with the same `gcloud auth application-default login
--scopes=...colaboratory` command. Values never appear in logs.

## Running it

Actions → **gpu-run** → Run workflow:

| action | cost | what it does |
| --- | --- | --- |
| `check` | free | sign-ins, Kaggle GPU hours left this week, Colab balance, whether the rung fits each GPU |
| `launch` | Kaggle quota, or Colab units up to `max_units` | tests first; then Kaggle; Colab only if Kaggle refuses or fails early |
| `collect` | free (Colab units only with `fallback_colab`) | fetches a Kaggle run that was still running when `launch` ended |

Results are committed to the `gpu-results` branch under `runs/<run name>/`: `status.json`, the
`results/` folder, and a log for each step.

## What happens, in order

**Kaggle** (free: about 30 GPU hours a week, 2 GPU sessions at once, 12 hours per session).
- It's skipped when the rung doesn't fit a 16 GB T4, needs more than one session, or the week's
  hours are short.
- The push names no accelerator. On this account, pushes that named one sat queued for hours.
- A refused push (both GPU sessions busy, or no quota left) or an early failure (no GPU, install
  error, failed step) moves on to Colab.
- A run that is still queued is left alone, so the same work never runs twice.
- A run still healthy after 10 minutes keeps running on Kaggle; use `collect` later.

**Colab** (prepaid units, about $0.10 each; measured on this account: T4 1.24–1.40 units/h,
L4 2.81 units/h).
- It starts only if all of these hold:
  - the balance stays above a floor kept for Mochizuki (`min_balance`, 20 units) plus this run's cap;
  - the run is expected to finish within `max_units` on the cheapest GPU that fits;
  - no other GPU machine is running on the account.
- It asks for the GPUs cheapest first (T4, then L4), caps the run's length at `max_units` worth of
  time, and always stops the machine. If the GitHub job is cancelled, the machine stops by itself.
- It never touches a machine it didn't start.

## Sharing the accounts with Mochizuki

- **Kaggle** allows 2 GPU sessions at a time for the whole account. When Mochizuki holds both, Medha's
  push is refused and the run moves on to Colab.
- **Colab:** when Mochizuki starts a batch, it stops every GPU machine on the account it didn't start,
  and that would include Medha's. Medha therefore doesn't start while another GPU machine is running.
  If its machine is stopped mid-run anyway, every step that had already finished is kept.
- **Spending:** units Medha spends come out of the balance Mochizuki's film budget uses, which is
  what the 20-unit floor protects.

## First run: `calibrate` on Kaggle, 7 Dec 2026

The Kaggle push was accepted, queued, then ran on a Tesla T4 (2 GPUs, 15.6 GB each, fp16). Colab was
not needed. It stood down anyway, because Mochizuki had an L4 running on the account. The step took
17.7 minutes; results are in `gpu-results:runs/calibrate-20261207-092138/`.

| Arm | Retention | New facts learned | Known facts (held out / bank) | Text loss drift | Seconds |
| --- | --- | --- | --- | --- | --- |
| cps | 0.7 | 0.7 | 0.94 / 1.00 | -0.0003 | 571 |
| cps-sft | 0.8 | 0.8 | 0.94 / 1.00 | -0.0003 | 289 |
| lora-replay | 1.0 | 1.0 | 0.33 / 0.29 | +0.155 | 105 |

With one seed and 10 writes this is a smoke test, not a result. fp16 on the T4 ran clean (no NaNs).

**Correction, same day: the comparison flattered CPS.** Reading the raw curves showed three problems,
fixed for the `facts-fair` rung:
- The CPS writer was given the known-fact bank and half the text corpus to protect, while LoRA-replay
  replayed only the new facts and was forced through at least 20 steps at lr 2e-4 on its first fact
  (held-out text loss +2.5 nats after one write). LoRA now replays the same protected material, stops
  as soon as a fact is learned, and picks its learning rate on separate validation facts.
- Held-out known facts went 18/18 to 17/18 at the first CPS checkpoint, identically in both CPS arms,
  then never moved. The base was scored one fact at a time and the checkpoints as a batch (fp16), so the
  base is now scored the same way and the lost facts are listed by index.
- CPS's real weakness is writing, not forgetting: writes #2, #3 (both arms) and #5 (cps) never took.
  Every write now records why (slots added, offsets left uncovered, subject gate, steps, losses). The cost model predicted 895 s of bench compute against 965 s measured (x1.08, stored in
`infra/hf/calibration.json`). It under-predicted cps-sft (x1.87) and over-predicted cps (x0.88).

## Which rungs fit

| Rung | Kaggle T4 | Colab T4 | Colab L4 |
| --- | --- | --- | --- |
| `calibrate` (Qwen3-4B, 10 writes) | ~0.5 h (up to 0.9) | ~0.5 h, at most ~1.2 units | ~0.4 h, at most ~1.9 units |
| `gate` (CAC pass@64) | ~0.6 h (up to 1.3) | ~0.7 h, at most ~2.1 units | ~0.4 h, at most ~2.2 units |
| `facts-fair` (30 writes x 2 seeds, fair LoRA) | ~2.3 h (up to 3.9) | ~2.1 h, at most ~5.1 units | ~1.8 h, at most ~7.4 units |
| `open` (gate, then open-ended CAC, 3 arms) | ~2.4 h (up to 5.2) | vLLM: skipped on T4 | ~1.7 h, at most ~9.4 units |
| `cse` (CSE vs consolidate-everything, 2 seeds) | ~4.9 h (up to 7.8) | ~4.6 h, at most ~10.1 units | ~4.4 h, at most ~17.1 units |
| `autonomy` (unattended cycles, 1 seed) | ~4.8 h (up to 7.1) | ~4.5 h, at most ~9.3 units | ~4.4 h, at most ~16.9 units |
| `rung1-benches` | no: Gemma E4B needs ~21 GB | no | no (22 GB is too tight) |
| `rung1-cac` | no: ~150 h, more than a 12-hour session | no: ~180 h | no: ~90 h |

These are the cost model's numbers (`python scripts/infra/hf_job.py compare`). The full rungs need either
larger GPUs (docs/WHERE_TO_RUN.md) or splitting into session-sized pieces, which is not built yet.
CAC on a T4 (vLLM, fp16) has never been run, so the `gate` rung is the first real test of it. vLLM reserves
KV cache for one sequence of the model's full context and refuses to start if it does not fit: Qwen3-4B's
40,960 tokens need about 5.6 GiB, and a 16 GB T4 has about 3.5 GiB left after the fp16 weights. The
backend now caps the context at 16k tokens (CAC prompts are about 3k). The `gate` run queued on 7 Dec was
launched before that fix. It sat in Kaggle's queue for over six hours, and its deadline had been fixed at
the push, so when it finally started it was already past it: it skipped its only step and reported
"complete" with no result. A Kaggle job's time budget now counts from its own start, and `open` runs the
gate again with both fixes.

**A run Kaggle never starts.** A queued run holds one of the account's 2 batch GPU sessions, and Kaggle
refuses every other push meanwhile. Two ways out, both limited to Medha's own `medha-*` notebooks that are
still queued or running:
- `action=withdraw` deletes the rung's notebook.
- `launch` with `withdraw_queued` gives Kaggle `kaggle_wait` minutes to start the run; if it has not
  started, it is deleted and Colab takes the run (within `max_units`). It is never done twice.

**The scale-up, on free GPUs only (owner's call, 8 Dec: Colab or Kaggle, no other providers).** Every scale-up
rung is the `open` rung with only the model changed. Kaggle gives two T4s per session: training uses one, but
vLLM now splits a model that one T4 cannot hold (tensor parallel), and the cost model knows it. Qwen's own
4-bit AWQ builds (Apache 2.0) make 14B fit; AWQ runs on Turing in vLLM.

| Rung | Model | Kaggle (2x T4, free) | Colab |
| --- | --- | --- | --- |
| `open` | Qwen3-4B | one T4, ~3.1 h | L4 ~1.7 h without the frozen arm, ~4.1 units (ran 8 Dec) |
| `open-8b` | Qwen3-8B, fp16 | split over both T4s, ~3.2 h (up to ~6.7) | L4 too long for one watched job |
| `open-4b-awq` | Qwen3-4B, 4-bit | one T4, ~2.2 h (up to ~4.6) | L4 ~1.7 h |
| `open-8b-awq` | Qwen3-8B, 4-bit | one T4, ~4.3 h (up to ~9.2) | L4 ~2.9 h |
| `open-14b-awq` | Qwen3-14B, 4-bit | split over both T4s, ~4.6 h (up to ~9.6) | L4 ~5 h |
| `open-14b` | Qwen3-14B, bf16 | does not fit | A100 only (rarely granted), ~1.8 h, ~10.6 units |

| `selfplay2-canary` | Qwen3-4B + a vLLM rollout server | both T4s (training on one, the server on the other), ~0.5 h | A100 only, ~0.4 h, ~2.3 units: set `max_units` to 5 so the 30-minute budget of a 3-unit cap is not tight |
| `selfplay2-4b-s*-{world,anchored}` | Qwen3-4B + the server, 250 updates | both T4s, ~8.5 h | A100 only (shared GPU), ~2.9 h, ~17 units: set `max_units` to 20 |

**Which Colab GPU a rung uses (`gpus`, default `T4,L4,A100`, cheapest first).** Every listed GPU is checked on its own: the
rung must fit it, its expected cost must be within `max_units`, and it must not outlast the watching job. A GPU that fails is
not asked for, and when none passes the failure says why for each one and which GPU would work. The self-play rungs hold
training and a rollout server on one GPU, which only an A100 allows (a T4 or L4 leaves no room for the server). A100s are
often not granted: the launch then ends with "no GPU granted" and nothing is spent. `action = check` previews all of this
for free.

Every open-ended rung now carries four arms: cac (every surviving lead), exemplars (memory without
abstraction), matched (cac's compute, no library) and frozen (cac's compute, and the search policy never
learns from the system's own solutions). Read the ladder two ways: full precision (4B, 8B), and one 4-bit
precision (4B, 8B, 14B).

**Thinking-mode bake-off (`think`):** the gate alone with Qwen3 thinking at 4B, 8B and 14B-AWQ, pass@8 on 10
tasks a depth, ~3.6 h in one free Kaggle session (4B ~1.5 h, 8B ~1.1 h, 14B ~0.7 h). Thinking answers run
about 2,000 tokens and a T4 holds only a few at once, hence the smaller size. `open-4b-awq`
against `open` shows what 4-bit alone changes.

The weekly Kaggle quota (about 30 GPU hours) is shared with Mochizuki. All four new rungs together are
about 14.5 GPU hours.

## Precision

T4s have no native bf16. Medha now uses fp16 there instead of the bf16 that PyTorch emulates slowly
(`medha/utils/device.py`), and bf16 on L4, A100 and newer GPUs.

## 9 Dec: what changed for GPU runs (branch fix-ceilings)

- **A failed gate now stops the rung.** A CAC step that follows a gate on its model runs only if that gate says
  PROCEED (pass@64 >= 0.20). Otherwise it exits with code 75 and the job records it and every later step as
  skipped (`gate_stopped` in status.json). The 8 Dec open run went ahead at 0.0625.
- **An open-ended rung's gate measures the stream the run faces**: the growing world, irreducible tasks and the
  primitives the LLM may call, written to `gate_<preset>_open.json`.
- **New rungs:** `facts-ctx1` (facts-fair with a one-position CPS address, about 1.1 h) and `cse-fair` (CSE against
  consolidate-everything, both taught the same two forms, held-out form reported, about 2.5 h).
- **Expert iteration** (`scripts/run/run_compile.py`) runs one generation on an open run's verified solves (LoRA, so a
  4B model fits a T4) and saves a promoted student as an adapter for `run_cac.py --adapter`. It is not a rung
  yet: the cost model needs a profiled workload for the compile step first.

## 10 Dec: the thinking gate hit Kaggle's limit, and what changed

`open-think-20261209-171722` (the open-ended gate with Qwen3 thinking, 1,280 answers of up to 4,096 tokens) was
stopped by Kaggle after its 11.75 h run limit: "exceeded the max allowed execution duration, exit code 137". It
had been priced at 6.2 h, and it left no results: the gate wrote its file only at the end, and the runner copied
results only after a step ended.

- **Both T4s for long answers.** Qwen3-4B fits one T4, so vLLM ran on one: about 22,600 tokens of KV cache, about 5
  reasoning answers at once, the second T4 idle. Thinking runs now split over both GPUs when there are two
  (`ModelSpec.vllm_tp(long_answers=True)`, the same rule in the backend and the cost model): about 100,800 tokens.
- **The cost model prices what it missed.** Every decode step reads the KV cache of the answers in flight, not just
  the weights; and reasoning answers average about 3,000 tokens (expected) up to the 4,096 cap (pessimistic), the
  only lengths consistent with the killed run. On one T4 that gate now prices at 13 h; on two, 3.5 h (4.8 h
  pessimistic).
- **Nothing measured is lost again.** The gate writes its result after every depth (verdict `PARTIAL` until all are
  done, which never lets an open-ended run proceed). The job runner saves results every 5 minutes during a step,
  and stops a step still running at the run's own deadline, 10 minutes before the platform's hard limit, so its
  partial results are packed and collected.

## When Kaggle's weekly GPU hours run out

`launch` with order `kaggle,colab` already handles it. The Kaggle step checks the sign-in and `kaggle quota`, and if
the week's GPU hours left are fewer than the run's pessimistic estimate it moves on to Colab ("only X GPU hours left
this week"); a refused push moves on too. Colab then starts only if all of these hold:

- a Colab GPU fits the rung (for vLLM rungs the T4 is skipped, so in practice an L4);
- the pessimistic hours times the GPU's units per hour (L4: 2.81) fit `max_units`;
- the run ends while the GitHub job driving it lives (about 5.3 h);
- the balance stays above the 20-unit floor kept for Mochizuki plus this run's cap.

`open-think` does not pass the third (7-10 h on one L4) nor `max_units` 3 (about 27 units). Use
**`open-think-small`** (8 samples on 10 tasks a depth): about 1.9 h on an L4, at most about 7.4 units, so launch it
with `max_units` 8; on Kaggle it takes about 1-1.4 h. Clearing 0.20 at pass@8 is a stricter bar than at pass@64.

**8B thinking gates** (both 8 samples on 10 tasks a depth, on the open-ended stream):
- `open-think-8b`: Qwen3-8B in full precision. 16.4 GB of weights split over Kaggle's two T4s leave room for about
  10 reasoning answers at once: about 2.4-3.3 h on Kaggle. On one Colab L4 about one answer fits at a time
  (9-12 h), so launch it with order `kaggle`.
- `open-think-8b-awq-small`: Qwen's 4-bit AWQ build of Qwen3-8B (Apache 2.0, 5.7 GB): about 1.1-1.5 h on Kaggle,
  1.7-2.3 h and at most about 6 units on a Colab L4 (launch with `max_units` 8). 4-bit is a little weaker than
  full precision, so the two are not quite the same model.

## 11 Dec: the small thinking gates are paired experiments

Before the 8B thinking run, the whole path (workflow, launch, runner, gate, backend, parsing, verifier) was reviewed.
Each of `open-think-small`, `open-think-8b` and `open-think-8b-awq-small` now runs **two gates on the same tasks**: the
model without thinking (1,024-token budget, so it is rarely cut off), then with thinking. The second gate compares
them task by task (`--baseline`): tasks solved only with thinking, only without, an exact sign test and a bootstrap
CI, in `paired` of `results/cac/gate_*_think_open.json`. A result reads as "thinking solved X more of the same N tasks,
p = ...", not as a number set beside an older run on other tasks.

| Rung | Tasks (paired) | Kaggle (2 x T4) | Colab (L4) | launch with |
| --- | --- | --- | --- | --- |
| `open-think-small` (Qwen3-4B) | 40 | 1.3-1.9 h | 2.4-3.3 h, at most ~9.4 units | `max_units` 10 |
| `open-think-8b` (Qwen3-8B) | 80 | 5.9-8.0 h | does not fit | order `kaggle` |
| `open-think-8b-awq-small` (Qwen3-8B-AWQ) | 40 | 1.4-2.0 h | 2.1-2.9 h, at most ~8.2 units | `max_units` 9 |

What changed for these runs, all tested:
- **The whole answer is judged.** Only `solve()`'s own lines used to be verified, so a correct answer that defined a
  helper function was a failure, as was one importing `typing` for hints. Now every code block after `</think>` is
  read; top-level functions and assignments are kept, the last `solve` wins; prints, asserts and example calls are
  dropped; type hints and `typing` imports are dropped; any other import still reaches the sandbox, which refuses it.
- **Thinking samples as Qwen recommends:** temperature 0.6, top-p 0.95, top-k 20 (without top-k, repetition loops can
  spend the whole budget).
- **Budget forcing:** an answer whose reasoning hit 4,096 tokens before `</think>` is closed and asked for its answer
  (up to 512 more tokens). It must still pass the hidden tests; the cost model counts the extra tokens.
- **8 examples per task** on the open-ended stream (was 4): with 4, 3-20% of tasks are fit by a shorter, wrong
  program. Both arms of a pair see the same tasks.
- **Diagnostics per depth:** how many answers closed their reasoning, were cut off (and forced), or carried no
  reasoning tags (in thinking mode that would mean the tags were stripped, which would make the result suspect),
  and the answer lengths (mean, p50, p90, share at the cap).
- **A step is stopped 2 minutes before its deadline,** so it has time to pack before Colab's watcher gives up.

## 12 Dec: `compile-pilot`, can the search teach the model?

In every real run so far the model's weights never changed, and the model solved 1 of 519 tasks; the symbolic search
and library solved the rest. `compile-pilot` tests whether that experience can flow into the weights (one generation
of expert iteration, `scripts/run/run_compile.py`):

1. **experience** (step 1): a CPU replay of the open-ended loop with no LLM (20 cycles, about 50 s; 345 verified
   programs of 1-11 steps) is the corpus. Qwen3-4B is measured once without it (no library, no search, pass@8 on 12
   fresh tasks a depth at depths 1-8 of the run's final world), a LoRA student is distilled from the corpus, and the
   student is measured on the same tasks.
2. **dreams** (step 2, the control): as many random programs of the same lengths from the DSL's prior (no world
   routines), the same corpus weights, the same distillation, judged on the same tasks; it reuses step 1's replay and
   base scores (the task fingerprint must match).

The report also splits each score into tasks some corpus program already computes (recall) and the rest
(generalisation). Pre-registered pass: experience beats the base by at least 0.10 overall and the control by at least
0.05. About 1.7 h on a Kaggle T4 (3.3 h pessimistic), or 1.5 h on a Colab L4 (at most about 8.3 units).

What made it fit a 16 GB T4: the distiller now builds logits only at the scored positions (full-vocabulary fp32
logits at every position were 1.7 GB a tensor), applies the KL anchor to the answer tokens (`kl_on="target"`), and
checkpoints activations. HF sampling shares one generate call between two prompts. HF generation is priced at twice
the vLLM time model (`HF_GENERATE`, not yet measured: the first run's `timing` in report.json will set it).

**12 Dec result:** passed. Experience 0.562, base 0.115, control 0.219; generalisation on uncovered tasks 0.306
against 0. Details are in research/LEADS.md.

## `selfteach`: generations of expert iteration (scripts/run/run_selfteach.py)

- **Generation 1:** the compile-pilot's experience step, without its evaluation.
- **Generation g > 1:** two steps.
  1. A CAC run of 10 cycles with the latest student in the loop (vLLM plus the LoRA adapter), on the world
     continued from where the last run ended.
  2. A student distilled from the base on every generation's solves, recent generations weighted more.
- **Frozen control:** a no-LLM replay of each later generation's world and cycles, distilled the same way.
- **Judge:** at the end, `scripts/eval/judge_students.py` scores the base, g1-g3 and the frozen control on one fresh
  task set of the final world (depths 1-10, 12 tasks a depth, pass@8, hidden tests).
- **Deadline:** the step reads `MEDHA_DEADLINE`. It starts a generation only if that generation and the closing
  judge still fit (80 + 150 min), so partial runs still end judged.
- **Cost:** priced as the steps it runs plus the judge: about 4.4 h on a Kaggle T4, 8.9 h pessimistic.
