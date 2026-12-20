"""Decode the 262,144 heights of the C1a (problem 6.2) Lean witness (data/constructions/c1a-upper-bound-lean4, third-party
DATA, read only): each Lean file holds chunks `c<k>_j := (w, X)`; field i of width w in X (lowest first) is height
256*(chunk) + i; an all-zero chunk is (0, 0). Written independently from the README's description (their scripts are not
run). Checks the decoded sum against the README's S. Writes a JSON list of integers."""
import json, re, sys
from pathlib import Path

root = Path(sys.argv[1]); out = Path(sys.argv[2])
chunks = {}
for f in sorted(root.glob("C1aUpper/Data*.lean")):
    base = int(re.search(r"Data(\d)", f.name).group(1)) * 256
    text = f.read_text()
    for m in re.finditer(r"c\d+_(\d+)\s*:[^:=]*:=\s*\((\d+),\s*(0x[0-9a-fA-F_]+|0)\)", text):
        j, w, x = int(m.group(1)), int(m.group(2)), int(m.group(3).replace("_", ""), 0)
        chunks[base + j] = (w, x)
assert len(chunks) == 1024, f"found {len(chunks)} chunks"
heights = []
for k in range(1024):
    w, x = chunks[k]
    mask = (1 << w) - 1 if w else 0
    heights += [((x >> (i * w)) & mask) if w else 0 for i in range(256)]
S = sum(heights)
print("n", len(heights), "sum", S, "matches README S:", S == 637664628343675, "max height", max(heights))
out.write_text(json.dumps(heights))
