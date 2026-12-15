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

## Which rungs fit

The live rungs, their order and their planned Kaggle hours are in [`RUNS.md`](RUNS.md). Before launching, `action=check`
reports, per GPU, whether the rung fits, how long it should take and what it would cost. Rules that decide most cases:

- Census and self-play load through the memory planner (`medha/compute/memory.py`): 16-bit when it fits, else NF4 on both T4s.
  On Kaggle's 2x T4, Qwen3-4B and 8B run in 16-bit, and Qwen3-14B, Qwen2.5-Coder-14B and Phi-4 in NF4. Qwen3-32B in NF4 fits
  for generation only.
- A self-play arm needs a second GPU for its vLLM rollout server: both Kaggle T4s, or a Colab A100 shared.
- On Colab, vLLM jobs skip the T4; the L4 and the A100 are used if the run fits within `max_units`.

## Precision

T4s have no native bf16. Medha now uses fp16 there instead of the bf16 that PyTorch emulates slowly
(`medha/utils/device.py`), and bf16 on L4, A100 and newer GPUs.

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

