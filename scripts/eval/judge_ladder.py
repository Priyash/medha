"""Judge a ladder study against the conditions and predictions that were written before it ran.

    python scripts/eval/judge_ladder.py results/confirm3 --study confirm3 --seeds 100 119
    python scripts/eval/judge_ladder.py results/confirm4 --study confirm4 --seeds 120 139

(research/UNBOUNDED.md section 14 for confirm3, section 16 for confirm4.) It reads FOLDER/report/cost_per_level.json (the registered unit,
search evaluations), cost_per_level_total.json and cost_per_level_steps.json for the predictions that ask for the other two units, and the
per-seed files for the few that ask for a library size. Nothing here is a new analysis: each line is a statement of the registration, as
code, with the numbers behind it. A statement whose data are not there says MISSING, and the headline is only MADE when every condition
is TRUE (a MISSING condition is not a TRUE one). Written 13 Dec, before the first of the two studies was read."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("cost_per_level", ROOT / "scripts" / "eval" / "cost_per_level.py")
cpl = importlib.util.module_from_spec(_spec)
sys.modules["cost_per_level"] = cpl
_spec.loader.exec_module(cpl)


class Study:
    def __init__(self, folder, lo: int, hi: int):
        self.folder, self.lo, self.hi = Path(folder), lo, hi
        self.units = {u: self._read(n) for u, n in (("search", "cost_per_level.json"), ("total", "cost_per_level_total.json"),
                                                    ("steps", "cost_per_level_steps.json"))}

    def _read(self, name):
        p = self.folder / "report" / name
        return json.loads(p.read_text()) if p.exists() else None

    def arm(self, name, unit="search"):
        d = self.units.get(unit)
        return next((a for a in d["arms"] if a["arm"] == name), None) if d else None

    def contrast(self, a, b, unit="search"):
        d = self.units.get(unit)
        return next((c for c in d["contrasts"] if c["a"] == a and c["b"] == b), None) if d else None

    def runs(self, name):
        return cpl.load_runs(self.folder, name, self.lo, self.hi)


def fmt(x, nd=2, sign=False):
    return "n/a" if x is None else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def interval(c, key="level", nd=2):
    return f"{fmt(c[key + '_diff'], nd, True)} [{fmt(c[key + '_lo'], nd, True)}, {fmt(c[key + '_hi'], nd, True)}]"


def prices(a, lo, hi):
    """Prices of the windows (the first skipped, as in the registered slope) whose level is in (lo, hi]."""
    return [cpl.price(r) for r in a["rows"][1:] if lo <= r["level"] <= hi]


def ratio(a, mid=(8.0, 52.0), top=(52.0 + 1e-9, 1e9)):
    """Median price over the top windows divided by the median over the middle windows (None when either is empty)."""
    m, t = prices(a, *mid), prices(a, *top)
    return (median(t) / median(m)) if m and t else None


def thirds(a):
    """Top third of the climb over its middle third: the median price over windows at levels (2N/3, N] over those at (N/3, 2N/3]."""
    n = a["final_level"]
    return ratio(a, mid=(n / 3, 2 * n / 3), top=(2 * n / 3 + 1e-9, n))


class Verdicts:
    def __init__(self):
        self.rows = []

    def add(self, key, ok, text):
        self.rows.append((key, ok, text))

    def get(self, key):
        return next((v for k, v, _ in self.rows if k == key), None)

    def show(self):
        for k, v, t in self.rows:
            tag = {True: "TRUE   ", False: "FALSE  ", None: "MISSING"}[v]
            print(f"{k:<5} {tag} {t}")


def _all(*xs):
    """True when all are True, False when any is False, None when none is False but one is missing."""
    if any(x is False for x in xs):
        return False
    return None if any(x is None for x in xs) else True


def _cls(S, arm, unit="search"):
    a = S.arm(arm, unit)
    return None if a is None else a["class"]


def _fit(S, arm):
    a = S.arm(arm)
    return None if a is None or not a.get("wiser") else a["wiser"]["verdict"]


def _beats(c, level_min, strict_lo=True):
    """A paired difference of final levels of at least level_min whose interval lies above 0."""
    if c is None:
        return None
    return c["level_diff"] >= level_min and (c["level_lo"] > 0 if strict_lo else True)


def macros_at(S, arm, cycle):
    runs = [m for m in S.runs(arm) if len(m["diag"]["series"]) >= cycle]
    return None if not runs else mean(m["diag"]["series"][cycle - 1].get("macros", float("nan")) for m in runs)


def macros_last(S, arm):
    runs = S.runs(arm)
    return None if not runs else [m["diag"]["series"][-1].get("macros", float("nan")) for m in runs]


def judge_confirm3(S):
    V = Verdicts()
    R, A = "ladder-w1-hier-retire", "ladder-w1-hier-audit"
    c = S.contrast(R, A)
    V.add("R1", _beats(c, 10), f"(a') retire minus hier-audit final level {interval(c) if c else 'n/a'}; needs >= +10 and interval above 0")
    ra = S.arm(R)
    V.add("R2a", None if ra is None else ra["class"] == "FLAT",
          f"(b') retire class in search evaluations: {ra and ra['class']} (slope {ra and fmt(ra['slope'], 3, True)} [{ra and fmt(ra['slope_lo'], 3, True)}, {ra and fmt(ra['slope_hi'], 3, True)}])")
    V.add("R2b", None if ra is None else ra["final_level"] >= 60, f"retire mean final level {ra and fmt(ra['final_level'], 1)}; needs >= 60")
    fv = _fit(S, R)
    V.add("R3", None if fv is None else fv != "BOUNDED", f"(c') retire held-out fit: {fv}")
    negs = []
    for n in ("iid-hier-retire", "ladder-w1-nk-audit"):
        a = S.arm(n)
        negs.append(None if a is None else (a["final_level"] <= 5 and a["class"] != "FLAT"))
    V.add("R4", _all(*negs), "(d') negative controls: " + "; ".join(
        f"{n} final {fmt(S.arm(n)['final_level'], 1) if S.arm(n) else 'n/a'}, class {S.arm(n) and S.arm(n)['class']}"
        for n in ("iid-hier-retire", "ladder-w1-nk-audit")) + "; each needs <= 5 and not FLAT")
    aa = S.arm(A)
    rr, ar = ra and ra.get("retention"), aa and aa.get("retention")
    V.add("R5a", None if rr is None else rr["all"] < 0.5, f"retire's last audit solves {rr and fmt(rr['all'])}; needs < 0.5")
    V.add("R5b", None if rr is None or ar is None else ar["shallow_half"] - rr["shallow_half"] >= 0.2,
          f"shallower-half retention: control {ar and fmt(ar['shallow_half'])}, retire {rr and fmt(rr['shallow_half'])}; needs control higher by >= 0.2")
    nr = S.arm("ladder-w1-retire")
    V.add("R6a", None if nr is None else nr["final_level"] <= 25, f"ladder-w1-retire (no macros of macros) final {nr and fmt(nr['final_level'], 1)}; needs <= 25")
    c = S.contrast(R, "ladder-w1-retire")
    V.add("R6b", _beats(c, 20), f"hier-retire minus ladder-w1-retire {interval(c) if c else 'n/a'}; needs >= +20 and interval above 0")
    c4, c16 = S.contrast("ladder-w1-hier-retire4", R), S.contrast("ladder-w1-hier-retire16", R)
    V.add("R7", None if c4 is None or c16 is None else abs(c4["level_diff"]) <= 8 and abs(c16["level_diff"]) <= 8,
          f"retire4 minus retire {c4 and fmt(c4['level_diff'], 2, True)}, retire16 minus retire {c16 and fmt(c16['level_diff'], 2, True)}; each within 8")
    c = S.contrast("ladder-w4-hier-retire", "ladder-w4-hier-audit")
    V.add("R8", _beats(c, 5), f"w4 retire minus w4 audit {interval(c) if c else 'n/a'}; needs >= +5 and interval above 0")
    ma, mr = macros_at(S, A, 100), macros_at(S, R, 100)
    V.add("R9", None if ma is None or mr is None else ma >= 20 and mr <= 8,
          f"macros at cycle 100: control {fmt(ma, 1) if ma is not None else 'n/a'}, retire {fmt(mr, 1) if mr is not None else 'n/a'}; needs >= 20 and <= 8")
    V.add("R10a", None if _cls(S, R, "total") is None else _cls(S, R, "total") == "FLAT", f"retire class under total: {_cls(S, R, 'total')}")
    V.add("R10b", None if _cls(S, R, "steps") is None else _cls(S, R, "steps") == "FLAT", f"retire class under steps: {_cls(S, R, 'steps')}")
    conds = [V.get(k) for k in ("R1", "R2a", "R2b", "R3", "R4")]
    return V, conds, ("(a')", "(b') class", "(b') level", "(c')", "(d')")


def judge_confirm4(S):
    V = Verdicts()
    F, C, F256 = "ladder-w1-hier-finish-new", "ladder-w1-hier-audit256", "ladder-w1-hier-finish256"
    RT, A = "ladder-w1-hier-retire", "ladder-w1-hier-audit"
    c = S.contrast(F, C)
    V.add("F1", _beats(c, 20), f"(a'') finish-new minus audit256 final level {interval(c) if c else 'n/a'}; needs >= +20 and interval above 0")
    fa = S.arm(F)
    V.add("F2a", None if fa is None else fa["class"] == "FLAT",
          f"(b'') finish-new class in search evaluations: {fa and fa['class']} (slope {fa and fmt(fa['slope'], 3, True)} [{fa and fmt(fa['slope_lo'], 3, True)}, {fa and fmt(fa['slope_hi'], 3, True)}])")
    V.add("F2b", None if fa is None else fa["final_level"] >= 75, f"finish-new mean final level {fa and fmt(fa['final_level'], 1)}; needs >= 75")
    fv = _fit(S, F)
    V.add("F3", None if fv is None else fv != "BOUNDED", f"(c'') finish-new held-out fit: {fv}")
    fr = fa and fa.get("retention")
    V.add("F4", None if fr is None else fr["all"] >= 0.9, f"(d'') finish-new last audit solves {fr and fmt(fr['all'])}; needs >= 0.9")
    c = S.contrast(F, RT)
    V.add("F5", None if c is None or c.get("retention_diff") is None else c["retention_diff"] >= 0.5 and c["retention_lo"] > 0,
          "finish-new minus retire, last audit " + (f"{fmt(c['retention_diff'], 2, True)} [{fmt(c['retention_lo'], 2, True)}, {fmt(c['retention_hi'], 2, True)}]"
                                                     if c and c.get("retention_diff") is not None else "n/a") + "; needs >= +0.5 and interval above 0")
    V.add("F6", None if c is None else c["level_hi"] < 0, f"finish-new minus retire final level {interval(c) if c else 'n/a'}; needs the interval below 0")
    rt = None if fa is None else ratio(fa)
    rt94 = None if fa is None else ratio(fa, top=(52.0 + 1e-9, 94.0))
    V.add("F7", None if rt is None else 1.5 <= rt <= 6, f"finish-new median price, windows above level 52 over windows at 8 to 52: {fmt(rt)} (windows up to 94 only: {fmt(rt94)}); needs 1.5 to 6")
    c = S.contrast(F, F256)
    V.add("F8", _beats(c, 5), f"finish-new minus finish256 {interval(c) if c else 'n/a'}; needs >= +5 and interval above 0")
    ia = S.arm("iid-hier-finish-new")
    V.add("F9", None if ia is None else ia["final_level"] <= 5 and ia["class"] != "FLAT",
          f"(e'') iid-hier-finish-new final {ia and fmt(ia['final_level'], 1)}, class {ia and ia['class']}; needs <= 5 and not FLAT")
    c = S.contrast("ladder-w4-hier-finish-new", "ladder-w4-hier-audit256")
    V.add("F10", _beats(c, 5), f"w4 finish-new minus w4 audit256 {interval(c) if c else 'n/a'}; needs >= +5 and interval above 0")
    c = S.contrast(C, A)
    ml = macros_last(S, A)
    within = None if c is None else abs(c["level_diff"]) <= 1
    under = None if ml is None else mean(ml) < 64
    V.add("F11", _all(within, under),
          f"audit256 minus audit {interval(c) if c else 'n/a'} (needs |diff| <= 1); macros of the cap-64 control at the end: "
          f"mean {fmt(mean(ml), 1) if ml else 'n/a'}, max {fmt(max(ml), 0) if ml else 'n/a'} (needs mean < 64; max < 64 would mean the cap never bound in any seed)")
    c = S.contrast(RT, A)
    V.add("F12", _beats(c, 10), f"retire minus audit {interval(c) if c else 'n/a'}; needs >= +10 and interval above 0")
    V.add("F13", None if _cls(S, F, "total") is None else _cls(S, F, "total") == "FLAT", f"finish-new class under total: {_cls(S, F, 'total')}")
    conds = [V.get(k) for k in ("F1", "F2a", "F2b", "F3", "F4", "F9")]
    return V, conds, ("(a'')", "(b'') class", "(b'') level", "(c'')", "(d'')", "(e'')")


def sentence_numbers(S, study):
    arm = "ladder-w1-hier-retire" if study == "confirm3" else "ladder-w1-hier-finish-new"
    a = S.arm(arm)
    if a is None:
        return
    at = S.arm(arm, "total")
    print(f"\nNumbers for the registered sentence ({arm}):")
    print(f"  slope per level in search evaluations {fmt(a['slope'], 3, True)} [{fmt(a['slope_lo'], 3, True)}, {fmt(a['slope_hi'], 3, True)}],"
          f" mean final level N = {fmt(a['final_level'], 1)}")
    if at:
        print(f"  counting the admission tests: slope {fmt(at['slope'], 3, True)} [{fmt(at['slope_lo'], 3, True)}, {fmt(at['slope_hi'], 3, True)}] class {at['class']}")
    r = a.get("retention")
    if r:
        print(f"  last audit solves {fmt(r['all'])} of the fresh tasks (shallower half {fmt(r['shallow_half'])}, deeper half {fmt(r['deep_half'])})")
    x, y = thirds(a), (thirds(at) if at else None)
    print(f"  price over the top third of the climb over the middle third: {fmt(x)} in search evaluations, {fmt(y)} counting the admission tests")
    ctl = "ladder-w1-hier-audit" if study == "confirm3" else "ladder-w1-hier-audit256"
    ca = S.arm(ctl)
    if ca:
        print(f"  the same loop without it ({ctl}): mean final level M = {fmt(ca['final_level'], 1)}")
    if study == "confirm4":
        rt = S.arm("ladder-w1-hier-retire")
        if rt and rt.get("retention"):
            print(f"  retirement (repeated here) kept the price at {rt['class']} and solved only G = {fmt(rt['retention']['all'])} at the last audit; final level {fmt(rt['final_level'], 1)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--study", choices=("confirm3", "confirm4"), required=True)
    ap.add_argument("--seeds", nargs=2, type=int, default=[0, 10 ** 9])
    args = ap.parse_args(argv)
    S = Study(args.folder, *args.seeds)
    if S.units["search"] is None:
        sys.exit(f"no report/cost_per_level.json in {args.folder}")
    V, conds, names = (judge_confirm3 if args.study == "confirm3" else judge_confirm4)(S)
    V.show()
    verdict = _all(*conds)
    failed = [n for n, c in zip(names, conds) if c is False]
    missing = [n for n, c in zip(names, conds) if c is None]
    print("\nHEADLINE conditions " + ", ".join(names) + ": " + ("MADE" if verdict else "NOT MADE")
          + (f"; failed: {', '.join(failed)}" if failed else "") + (f"; missing: {', '.join(missing)}" if missing else ""))
    sentence_numbers(S, args.study)
    return V, verdict


if __name__ == "__main__":
    main()
