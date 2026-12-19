# Seed policy: conflict-driven tabu search, one point above the best valid set. While S is valid it grows: a free cell
# that blocks the fewest other free cells (min-blocking), else the cell creating the fewest violations; so S sits at
# size best+1 with some violations. Then every step swaps the best (conflicting point, cell) pair, even uphill, with
# tabu tenures (aspiration: a swap that makes S valid is always allowed). When stuck, ruin: drop KICK..KICK+KICK_EXTRA
# random points at once (they are tabu for a while) and grow again.
import numpy as np

SAMPLE = 12           # free cells scored with block_gain per min-blocking add
OUT_MIN = 5           # a removed cell may not come back for OUT_MIN + random(OUT_RANGE) steps
OUT_RANGE = 15
IN_MIN = 3            # an added cell may not leave for IN_MIN + random(IN_RANGE) steps
IN_RANGE = 5
STUCK = 120           # steps without a new best (or since the last ruin) before a ruin
KICK = 6              # a ruin drops KICK + random(KICK_EXTRA + 1) points
KICK_EXTRA = 4
KICK_TABU = 40        # steps a ruined cell stays out


def init(state, rng):
    state.memory.update(tabu=np.zeros(state.ncell, dtype=np.int64), kick=state.step)


def grow(state, rng, tabu):
    free = state.free_cells()
    ok = free[~tabu[free]]
    free = ok if len(ok) else free
    if len(free):
        cand = free if len(free) <= SAMPLE else rng.choice(free, SAMPLE, replace=False)
        gain = np.array([state.block_gain(int(c)) for c in cand]) + rng.random(len(cand))
        return ("add", int(cand[np.argmin(gain)]))
    b = state.block + rng.random(state.ncell)                 # random tie-break among the least violating
    b[state.in_set | tabu] = np.inf
    return ("add", int(np.argmin(b)))


def propose_move(state, rng):
    m = state.memory
    if "tabu" not in m:
        init(state, rng)
    tabu = m["tabu"] > state.step
    if state.step - max(state.best_step, m["kick"]) > STUCK and state.size > 2 * (KICK + KICK_EXTRA):
        m["kick"] = state.step
        out = rng.choice(state.points(), KICK + int(rng.integers(KICK_EXTRA + 1)), replace=False)
        m["tabu"][out] = state.step + KICK_TABU
        return [("remove", int(p)) for p in out]
    if state.violations == 0:
        return grow(state, rng, tabu)
    pts, D = state.swap_matrix()
    D = D.astype(np.float64)
    D[tabu[None, :] & (D + state.violations > 0)] = np.inf   # tabu cells, unless the swap makes S valid
    D[(state.conflicts() == 0) | tabu[pts]] = np.inf          # only conflicting, non-tabu points leave
    lo = D.min()
    if not np.isfinite(lo):
        return None
    i, j = np.nonzero(D == lo)
    k = int(rng.integers(len(i)))
    p, c = int(pts[i[k]]), int(j[k])
    m["tabu"][p] = state.step + OUT_MIN + int(rng.integers(OUT_RANGE))
    m["tabu"][c] = state.step + IN_MIN + int(rng.integers(IN_RANGE))
    return ("swap", p, c)


def accept(move, delta, state, rng):
    return True                       # violations are allowed; only valid sets are ever recorded
