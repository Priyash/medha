# The real 2k+ sweep: 7,413 papers crawled (1 December 2026)

## What was done

The crawl ran `research/literature_crawler.py` on GitHub Actions (`.github/workflows/crawl.yml`), which can reach the scholarly APIs; the Claude workspace cannot.

| Item | Count |
|---|---|
| Unique papers | **7,413** |
| With abstracts | 6,875 |
| Core topic: unbounded self-evolving intelligence (25 queries, arXiv) | 755 |
| Supporting topics (about 70 queries, OpenAlex, 2015 onward) | 6,658 |

- **Raw data:** branch `crawl-results`, file `research_notes/crawl/papers.jsonl` (with `triage.csv`). Counts per topic and per C1–C5 tag are in `crawl_summary.md`.
- **What was read:**
  - every title, scanned by keyword statistics;
  - the 110 highest-ranked core abstracts, as one result sentence each;
  - 14 core abstracts in full.
- **What was not read:** most of the 6,875 abstracts were triaged by code, not read. Read the leads below as coming from the core set.
- **Note on the core set:** OpenAlex's free quota ran out after the supporting topics (HTTP 401, then 429), so the core topic came from arXiv by exact-phrase search. 557 of the 755 core papers are from 2026: the field is very new.

## What the core literature says (2024–2026)

- **Open-ended recursive self-improvement is still bounded everywhere it has been measured.**
  - A survey of 1,250 RSI papers (arXiv 2607.07663) separates bounded self-refinement, which is convergent and evaluable, from open-ended RSI. Open-ended RSI "remains bounded by grounding requirements, collapse dynamics, and compute constraints on every measured axis".
  - A robot-harness study (2611.39595) reaches the cross-task level (L3) of a six-level scale. It gets one unresolved step of "improving how it improves" (L4), and no verified, safe recursive gain (L5).
- **Most self-improvement methods do not beat cheap baselines at matched cost.**
  - "The RSI Tax" (2611.13524): a bounded-note baseline matches Meta-Harness, EvoSkill and RRSI with 65.6–71.0% fewer tokens.
  - Verification is 74.8–93.6% of the self-improvement cost.
  - This matches Medha's own record: 4 of 6 leads tested so far lost to compute-matched controls.
- **Self-evolution erodes earlier capabilities.**
  - "Do Self-Evolving Agents Forget?" (2605.09315) finds capability erosion across all four channels: workflow, skill, model and memory.
  - "Off-policy merging beats on-policy self-distillation" (2610.05872): on-policy self-distillation causes reasoning collapse, while grafted SFT updates preserve capabilities.
  - *Medha:* CPS's exact isolation is the strong form of capability preservation. The compile step should test grafting/merging against distillation.
- **Greedy acceptance gates cause "false evolution"**: TRUST (2611.10787) and "When Is Enough Enough" (2610.04756).
- **Novelty supply is moving to executable environment generation.** SPADE (2608.19197) has one LLM write Gym-style environments with verification code, and uses regret with versus without privileged information as the curriculum signal.
- **Population-level evolution beats tree-structured evolution.** Group-Evolving Agents (2602.04837) reports 71.0% vs 56.7% on SWE-bench Verified, against tree-structured self-evolving methods.
- **The optimizer's own memory helps.** Self-Improvement Memory (2611.18856) records the rationale behind each edit, plus its predicted and observed outcomes. It adds +2.36 points (p = 0.003) when optimisation continues across benchmarks.

## Lead tested from the crawl: multi-round error control for adoption gates

**Test.** `research/false_evolution_experiment.py`, with gates in `medha/verification/sequential.py`.
- 300 proposed updates per run, 10 seeds.
- Effects: 60% useless, 20% harmful, 20% useful.

| Gate | True cumulative gain | Harmful adopted | Useless adopted | Verification tasks |
|---|---|---|---|---|
| greedy (observed gain > 0 on 50 tasks) | 2.63 | **10.7** | **78.7** | 15k |
| **Medha's per-round sealed A/B** (200 tasks, p < 0.05) | 2.89 | **0** | 7.5 | 60k |
| e-process + LORD++ (pre-registered) | 0.00 | 0 | 0 | 111k |
| e-process, fixed alpha (exploratory) | 2.97 | 0 | 1.8 | 110k |
| e-process + front-loaded LORD (exploratory) | 0.03 | 0 | 0 | 110k |

**Verdict: falsified as pre-registered.** LORD++ allots a first alpha of about 0.001. With rare discoveries it never earns more ("alpha death"), so it adopts nothing.

The exploratory e-process at a fixed alpha matches the per-round gate on gain and adopts fewer useless updates. But it costs about 84% more verification: null updates rarely stop early.

**What this means:**
- Greedy gates really do cause false evolution: about 11 harmful and 79 useless adoptions in 300 rounds.
- **Medha's existing per-round sealed A/B already prevents it.**
- Online FDR across hundreds of rounds starves adoption at realistic effect sizes.
- The anytime-valid machinery stays in the code as a tested utility. Its natural use is stopping a whole loop ("enough is enough"), not gating each update.

## Leads from the crawl, not yet tested (ranked)

1. **Grafting/merging instead of distillation in the compile step** (2610.05872), tested against `ReachPreservingDistiller` for capability erosion. Needs a real LM (Rung 1).
2. **Self-improvement memory for the proposer** (2611.18856). Store each heuristic proposal's rationale with its predicted and observed effect in the ledger, and condition later proposals on it. Cheap, and it fits `autonomy/heuristics.py`.
3. **Executable environment generation with regret from privileged information** (SPADE) as WACS tier-A novelty supply, gated by the Hughes novel-and-learnable test.
4. **A population of learners with shared certified experience** (Group-Evolving Agents) against one learner given K× compute. This is the compute-matched form of the earlier archive lead.
5. **An anytime-valid stopping rule for the whole loop** ("When Is Enough Enough"): stop a cell when its sequential test says further rounds add nothing, and move compute to another cell. Fits the learning-progress bandit.
