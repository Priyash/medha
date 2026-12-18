# Seed policy: plateau local search in the space of valid sets. Add a free cell whenever one exists; otherwise move a
# random point to a cell that is free once it has left (a swap with delta 0), avoiding recently moved cells; now and
# then drop a point (downhill, to open room) or go back to the best set found so far.
import numpy as np

P_REMOVE = 0.01       # when no cell is free: chance of dropping a random point
P_RESET = 0.0005      # chance of returning to the best set found so far
TABU = 10             # cells added or removed within this many steps are not moved again


def propose_move(state, rng):
    free = state.free_cells()
    if len(free):
        return ("add", int(rng.choice(free)))
    pts = state.points()
    if rng.random() < P_RESET:
        return ("reset",)
    if rng.random() < P_REMOVE:
        return ("remove", int(rng.choice(pts)))
    p = int(rng.choice(pts))
    d = state.swap_deltas(p)
    ok = np.flatnonzero((d == 0) & (state.last_changed < state.step - TABU))
    if len(ok) == 0:
        return None
    return ("swap", p, int(rng.choice(ok)))


def accept(move, delta, state, rng):
    return delta <= 0                 # never create a degenerate 5-subset
