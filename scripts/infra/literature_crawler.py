"""A real 2,000+ paper sweep, centred on UNBOUNDED SELF-EVOLVING INTELLIGENCE (the core topic), with
supporting topics for each of CAC-R's conditions, without a research agent: query OpenAlex for every topic in Medha's open
questions, deduplicate, keep title / year / venue / citations / abstract / arXiv id, and triage each paper
against CAC-R's conditions C1-C5 and the safety constraints by keyword scoring.

The cloud workspace cannot reach api.openalex.org; run this on your own machine (no API key needed):

    python research/literature_crawler.py --mailto you@example.com --per-query 200 --out research_notes/crawl

Outputs: papers.jsonl (everything), triage.csv (sorted by relevance, with condition tags), and
summary.md (counts per topic and condition, top papers per condition). Commit triage.csv + summary.md;
the synthesis (intuitions, leads) is then written from the triaged abstracts.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

# The main subject. These queries get `--core-multiplier` times more results and a relevance boost.
CORE = "self_evolving"
TOPICS = {
    CORE: ["self-improving artificial intelligence", "recursive self-improvement", "self-evolving agents",
           "self-evolving large language models", "self-improving language models", "autonomous self-improvement",
           "open-ended self-improvement", "unbounded learning open-ended", "lifelong learning agents",
           "continual self-improvement language model", "self-rewarding language models", "self-play reasoning",
           "self-training without human supervision", "learning to improve itself", "self-referential learning",
           "artificial general intelligence open-endedness", "intelligence explosion", "seed AI",
           "self-modifying agents", "agent self-evolution memory tools", "evolving neural networks open-ended",
           "autotelic agents", "never-ending learning", "self-improving code generation agents",
           "superintelligence path machine learning"],
    "reach": ["learned search heuristic program synthesis", "neural guided program search", "subgoal search planning",
              "adaptive subgoal search", "search distillation language model", "stream of search", "test-time training",
              "inference scaling laws", "test-time compute scaling", "tree search language model reasoning",
              "bottom-up program synthesis neural", "Monte Carlo tree search large language models"],
    "absorption": ["library learning program synthesis", "abstraction learning compression programs",
                   "hierarchical concept learning", "grammar induction neural", "skill discovery reinforcement learning",
                   "options discovery hierarchical reinforcement learning", "compositional generalization",
                   "model growth progressive training", "mixture of experts upcycling", "complementary learning systems",
                   "schema memory consolidation", "curriculum learning developmental"],
    "compile": ["expert iteration language model", "self-training reasoning rejection sampling fine-tuning",
                "reinforcement learning verifiable rewards pass@k", "entropy collapse reinforcement learning language model",
                "model collapse synthetic data", "self-distillation language models", "catastrophic forgetting fine-tuning",
                "loss of plasticity continual learning", "model merging task arithmetic"],
    "open_endedness": ["open-endedness artificial intelligence", "unsupervised environment design", "quality diversity",
                       "novelty search", "automatic curriculum learning progress", "self-play language model",
                       "automated scientific discovery language model", "procedurally generated reasoning tasks"],
    "verification": ["generative verifier reward model", "process reward model", "prover verifier game",
                     "self-verification large language models", "unit test generation large language models",
                     "autoformalization theorem proving", "weak-to-strong generalization", "debate AI safety",
                     "conformal risk control", "truth discovery source dependence"],
    "memory": ["knowledge editing large language models", "memory layers language model", "sparse memory finetuning",
               "continual pretraining language models", "retrieval augmented generation vs parametric memory",
               "cross-lingual knowledge transfer Indic languages", "Indic language benchmark"],
    "theory": ["recursive self-improvement", "Godel machine", "compression progress curiosity",
               "intelligence explosion economics", "returns to research ideas productivity", "evolvability",
               "cumulative cultural evolution ratchet"],
    "safety": ["reward hacking language models", "emergent misalignment", "chain of thought monitoring",
               "sandbagging evaluation awareness", "AI control evaluation"],
}

CONDITIONS = {
    "C1_reach": ["search", "subgoal", "planning", "test-time", "inference", "sampling", "exploration", "heuristic"],
    "C2_reach_preservation": ["pass@k", "diversity", "entropy", "collapse", "kl", "coverage", "mode"],
    "C3_tracking": ["forgetting", "continual", "plasticity", "drift", "replay", "non-stationary"],
    "C4_absorption": ["abstraction", "library", "concept", "hierarch", "composition", "skill", "grammar", "growth"],
    "C5_certified_signal": ["verif", "proof", "test", "reward model", "ground truth", "execution", "oracle"],
    "safety": ["hack", "misalign", "monitor", "deception", "sabotage", "sandbag"],
    "self_evolving": ["self-improv", "self-evolv", "self-play", "self-train", "recursive", "open-ended",
                      "lifelong", "autonomous", "self-reward", "self-modif", "unbounded", "never-ending"],
}


def abstract_from_index(inv) -> str:
    if not inv:
        return ""
    pos = {p: w for w, ps in inv.items() for p in ps}
    return " ".join(pos[i] for i in sorted(pos))


def fetch(query: str, per_query: int, mailto: str, since: int) -> list[dict]:
    out, cursor = [], "*"
    while len(out) < per_query and cursor:
        params = {"search": query, "per-page": 200, "cursor": cursor, "mailto": mailto,
                  "filter": f"from_publication_date:{since}-01-01",
                  "select": "id,doi,title,publication_year,cited_by_count,abstract_inverted_index,"
                            "primary_location,ids"}
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
        for attempt in range(6):  # transient 401/429/5xx happen; back off and retry
            try:
                req = urllib.request.Request(url, headers={"User-Agent": f"medha-crawler (mailto:{mailto})"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.load(r)
                break
            except Exception:  # noqa: BLE001
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        out += data.get("results", [])
        cursor = data.get("meta", {}).get("next_cursor")
        time.sleep(0.2)
    return out[:per_query]


def fetch_arxiv(query: str, n: int) -> list[dict]:
    """arXiv API (no key; one request every 3 s, per arXiv's terms). Returns OpenAlex-shaped records."""
    import xml.etree.ElementTree as ET

    ns = {"a": "http://www.w3.org/2005/Atom"}
    out, start = [], 0
    while len(out) < n:
        q = urllib.parse.urlencode({"search_query": f'all:"{query}"', "start": start,
                                    "max_results": min(100, n - len(out)), "sortBy": "relevance"})
        req = urllib.request.Request("https://export.arxiv.org/api/query?" + q,
                                     headers={"User-Agent": "medha-crawler"})
        with urllib.request.urlopen(req, timeout=60) as r:
            root = ET.fromstring(r.read())
        entries = root.findall("a:entry", ns)
        for e in entries:
            aid = e.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1]
            words = (e.findtext("a:summary", "", ns) or "").split()
            out.append({"id": "arxiv:" + aid.split("v")[0], "title": " ".join((e.findtext("a:title", "", ns)).split()),
                        "publication_year": int((e.findtext("a:published", "0000", ns))[:4]),
                        "cited_by_count": 0, "doi": "", "ids": {"arxiv": aid},
                        "abstract_text": " ".join(words), "abstract_inverted_index": None,
                        "primary_location": {"source": {"display_name": "arXiv"}}})
        time.sleep(3)
        if not entries:
            break
        start += len(entries)
    return out[:n]


def tags(text: str) -> list[str]:
    t = text.lower()
    return [c for c, kws in CONDITIONS.items() if any(k in t for k in kws)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mailto", required=True, help="your email (OpenAlex polite pool)")
    ap.add_argument("--per-query", type=int, default=100)
    ap.add_argument("--since", type=int, default=2015)
    ap.add_argument("--core-multiplier", type=int, default=3, help="more results for the core topic")
    ap.add_argument("--topics", nargs="*", default=None, help="only these topics (default: all)")
    ap.add_argument("--source", choices=["openalex", "arxiv"], default="openalex")
    ap.add_argument("--merge", default=None, help="an earlier papers.jsonl to merge into")
    ap.add_argument("--out", default="research_notes/crawl")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    papers: dict = {}
    topic_of = defaultdict(set)
    if args.merge and Path(args.merge).exists():
        for line in Path(args.merge).read_text().splitlines():
            r = json.loads(line)
            papers[r["id"]] = {"id": r["id"], "title": r["title"], "publication_year": r["year"],
                               "cited_by_count": r["cited_by"], "doi": r["doi"], "ids": {"arxiv": r["arxiv"]},
                               "abstract_text": r["abstract"], "primary_location": {"source": {"display_name": r["venue"]}}}
            topic_of[r["id"]].update(r["topics"])
        print(f"merged {len(papers)} earlier papers", flush=True)
    order = [t for t in TOPICS if t != CORE] + [CORE]  # core last: the first burst of requests was refused
    if args.topics:
        order = [t for t in order if t in args.topics]
    for topic in order:
        queries = TOPICS[topic]
        for q in queries:
            try:
                n = args.per_query * (args.core_multiplier if topic == CORE else 1)
                got = fetch_arxiv(q, n) if args.source == "arxiv" else fetch(q, n, args.mailto, args.since)
                for w in got:
                    papers.setdefault(w["id"], w)
                    topic_of[w["id"]].add(topic)
                print(f"{topic:15s} {q[:50]:50s} total {len(papers)}", flush=True)
            except Exception as e:  # noqa: BLE001 - keep crawling on a failed query
                print(f"failed: {q}: {e}", flush=True)
    rows = []
    with (out / "papers.jsonl").open("w") as f:
        for pid, w in papers.items():
            abstract = w.get("abstract_text") or abstract_from_index(w.get("abstract_inverted_index"))
            loc = (w.get("primary_location") or {}).get("source") or {}
            row = {"id": pid, "title": w.get("title") or "", "year": w.get("publication_year"),
                   "venue": loc.get("display_name", ""), "cited_by": w.get("cited_by_count", 0),
                   "doi": w.get("doi") or "", "arxiv": (w.get("ids") or {}).get("arxiv", ""),
                   "topics": sorted(topic_of[pid]), "abstract": abstract}
            row["conditions"] = tags(row["title"] + " " + abstract)
            row["relevance"] = (len(row["conditions"]) + len(row["topics"]) + min(3, (row["cited_by"] or 0) // 200)
                                + 3 * (CORE in row["topics"]) + 2 * ("self_evolving" in row["conditions"]))
            f.write(json.dumps(row) + "\n")
            rows.append(row)
    rows.sort(key=lambda r: (-r["relevance"], -(r["cited_by"] or 0)))
    with (out / "triage.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["relevance", "year", "cited_by", "title", "venue", "topics", "conditions", "doi", "arxiv"])
        for r in rows:
            w.writerow([r["relevance"], r["year"], r["cited_by"], r["title"], r["venue"], ";".join(r["topics"]),
                        ";".join(r["conditions"]), r["doi"], r["arxiv"]])
    by_topic = Counter(t for r in rows for t in r["topics"])
    by_cond = Counter(c for r in rows for c in r["conditions"])
    lines = [f"# Crawl summary: {len(rows)} unique papers (OpenAlex, since {args.since})", "",
             "| Topic | Papers |", "|---|---|"] + [f"| {t} | {n} |" for t, n in by_topic.most_common()]
    lines += ["", "| Condition tag | Papers |", "|---|---|"] + [f"| {c} | {n} |" for c, n in by_cond.most_common()]
    for c in CONDITIONS:
        top = [r for r in rows if c in r["conditions"]][:15]
        lines += ["", f"## Top papers tagged {c}", ""] + [f"- {r['title']} ({r['year']}, {r['cited_by']} cites)"
                                                         for r in top]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\n{len(rows)} unique papers -> {out}/triage.csv, summary.md")


if __name__ == "__main__":
    main()
