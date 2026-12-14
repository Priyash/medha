"""Fetch BIG-bench `list_functions` (250 subtasks, Apache 2.0) into data/list_functions/ -- run where github.com is reachable
(your own terminal, or a GPU job), then commit the folder so every run judges the same files.

    python scripts/infra/fetch_list_functions.py            # -> data/list_functions/c001.json ... c250.json

It lists the task folder through the GitHub API (so it does not guess the layout) and downloads each subtask's task.json.
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.github.com/repos/google/BIG-bench/contents/bigbench/benchmark_tasks/list_functions"
RAW = "https://raw.githubusercontent.com/google/BIG-bench/main/bigbench/benchmark_tasks/list_functions/{name}/task.json"


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "medha-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(description="Fetch BIG-bench list_functions into a folder of task.json files.")
    ap.add_argument("out", nargs="?", default="data/list_functions")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    entries = json.loads(get(API))
    # the subtasks are c001 ... c250; the task folder also holds folders that are not subtasks (no task.json)
    names = sorted(e["name"] for e in entries if e.get("type") == "dir" and re.fullmatch(r"c\d{3}", e["name"]))
    if not names:
        sys.exit(f"no subtask folders listed at {API}")
    got = 0
    for i, name in enumerate(names, 1):
        dest = out / f"{name}.json"
        if not dest.exists():
            try:
                dest.write_bytes(get(RAW.format(name=name)))
            except urllib.error.HTTPError as e:
                print(f"[{i}/{len(names)}] {name}: skipped ({e.code})", flush=True)
                continue
        got += 1
        print(f"[{i}/{len(names)}] {name}", flush=True)
    print(f"{got} subtasks in {out}")


if __name__ == "__main__":
    main()
