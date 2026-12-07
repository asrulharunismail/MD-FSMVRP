"""
Domino TSP: Domino Sequence (DS) construction + Domino Effect (D-E) search.

Algorithm
  * population of `rounds` tiles: tile 1 = Domino Sequence tour, others random;
    every tile is first improved with 2-opt + Or-opt
  * each iteration, every tile makes `rounds` D-E candidates and keeps the best
    one if it is shorter (improve-only)
  * D-E operator:
      1. remove spaced segments of 1..max_st consecutive nodes (~ruin rate * n nodes)
      2. kick: rotate the remaining tour
      3. reinsert removed nodes hardest-first: score every edge (a,b) by the
         squared distance from the node to the edge's weighted centroid,
         w1*D2(r,a) + (1-w1)*D2(r,b) - w1*(1-w1)*D2(a,b), shortlist the best
         edges, insert on the shortlisted edge with the smallest detour
      4. 2-opt + Or-opt on k-nearest neighbour lists, to a local optimum
  * ruin rate: random U(ruin_min, ruin_max) each iteration, or fixed
  * several independent runs (different seeds), best tour kept

Usage
  python domino_tsp.py a280.tsp          (or set TSP_FILE below, e.g. in Jupyter)
  from domino_tsp import *               (import rather than paste, so numba caches)
"""
import math
import time
from dataclasses import dataclass
import numpy as np
from numba import njit


@dataclass
class Config:
    max_it: int = 1000          # iterations per run
    rounds: int = 5             # tiles, and candidates per tile per iteration
    ruin_mode: str = "random"   # "random" = U(ruin_min, ruin_max) each iteration | "fixed"
    ruin_min: float = 0.05
    ruin_max: float = 0.30
    remove_rate: float = 0.20   # used when ruin_mode = "fixed"
    k: int = 7                  # shortlist size k-1 when the ruin rate > 0.2
    w1: float = 0.5             # centroid weight (0.5 = edge midpoint)
    max_st: int = 7             # longest removed segment
    gap: int = 3                # spacing between removed segments
    pl: int = 1                 # Domino Sequence players
    nn_k: int = 10              # neighbour-list size for 2-opt / Or-opt


# ------------------------------------------------------------------ data
def read_tsplib(path):
    """TSPLIB EUC_2D file -> distance matrix (rounded, as TSPLIB nint)."""
    xs, ys, inside = [], [], False
    for ln in open(path).read().splitlines():
        u = ln.strip().upper()
        if u.startswith("NODE_COORD_SECTION"):
            inside = True; continue
        if u.startswith("EOF"):
            break
        if inside and ln.strip():
            _, x, y = ln.split()[:3]
            xs.append(float(x)); ys.append(float(y))
    X, Y = np.array(xs), np.array(ys)
    return np.round(np.sqrt((X[:, None] - X[None]) ** 2 + (Y[:, None] - Y[None]) ** 2))


@njit(cache=True)
def tour_cost(t, D):
    c = D[t[-1], t[0]]
    for i in range(len(t) - 1):
        c += D[t[i], t[i + 1]]
    return c


# ------------------------------------------------------------------ Domino Sequence construction
def domino_construct(n, pl, D, rng):
    """Players take turns extending one chain at either end with their nearest node."""
    pl = max(1, int(round(pl)))
    m = math.ceil(n / pl)
    c = rng.permutation(n)
    C = -np.ones((pl, m), np.int64)
    C.flat[:n] = c                                   # player i holds row i
    I = int(rng.integers(n))
    E, T = [I], [I]
    C[C == I] = -1
    while (C >= 0).any():
        for i in range(pl):
            row = C[i]
            valid = row >= 0
            if not valid.any():
                continue
            dE = np.where(valid, D[np.maximum(row, 0), E[0]], np.inf)
            dT = np.where(valid, D[T[-1], np.maximum(row, 0)], np.inf)
            iE, iT = int(np.argmin(dE)), int(np.argmin(dT))
            if dE[iE] <= dT[iT]:
                E.insert(0, int(row[iE])); C[i, iE] = -1
            else:
                T.append(int(row[iT])); C[i, iT] = -1
    return np.array(E[:-1] + T, np.int64)


# ------------------------------------------------------------------ local search: 2-opt + Or-opt
@njit(cache=True)
def local_search(t, D, NN):
    """2-opt and Or-opt (segments of 1-3, either orientation) restricted to the
    neighbour lists NN, first improvement, run to a local optimum."""
    n = len(t)
    pos = np.empty(n, np.int64)
    for i in range(n):
        pos[t[i]] = i
    K = NN.shape[1]
    improved = True
    while improved:
        improved = False
        # 2-opt: new edge (a, c) with c a near neighbour of a
        for i in range(n):
            a = t[i]; b = t[(i + 1) % n]
            dab = D[a, b]
            for kk in range(K):
                c = NN[a, kk]
                if D[a, c] >= dab:
                    break
                j = pos[c]; d = t[(j + 1) % n]
                if c == b or d == a:
                    continue
                if D[a, c] + D[b, d] - dab - D[c, d] < -1e-9:
                    lo = (i + 1) % n                  # reverse b..c (cyclic)
                    length = (j - lo) % n + 1
                    for s in range(length // 2):
                        p1 = (lo + s) % n; p2 = (j - s) % n
                        x = t[p1]; t[p1] = t[p2]; t[p2] = x
                        pos[t[p1]] = p1; pos[t[p2]] = p2
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue
        # Or-opt: move segment t[i..i+L-1] next to a near neighbour
        for L in range(1, 4):
            for i in range(n):
                s0 = t[i]; s1 = t[(i + L - 1) % n]
                p = t[(i - 1) % n]; q = t[(i + L) % n]
                if q == s0 or p == s1:
                    continue
                gain = D[p, s0] + D[s1, q] - D[p, q]
                for end in range(2):
                    e = s0 if end == 0 else s1
                    for kk in range(K):
                        c = NN[e, kk]
                        if D[e, c] >= gain:
                            break
                        jc = pos[c]
                        if (jc - i) % n < L:
                            continue
                        for side in range(2):
                            if side == 0:
                                u = c; v = t[(jc + 1) % n]
                            else:
                                u = t[(jc - 1) % n]; v = c
                            if (pos[u] - i) % n < L or (pos[v] - i) % n < L:
                                continue
                            if u == p and v == q:
                                continue
                            add_f = D[u, s0] + D[s1, v] - D[u, v]
                            add_r = D[u, s1] + D[s0, v] - D[u, v]
                            if min(add_f, add_r) - gain < -1e-9:
                                seg = np.empty(L, np.int64)
                                for z in range(L):
                                    seg[z] = t[(i + z) % n]
                                if add_r < add_f:
                                    seg = seg[::-1].copy()
                                out = np.empty(n, np.int64)
                                w = 0
                                for z in range(n - L):
                                    out[w] = t[(i + L + z) % n]; w += 1
                                    if out[w - 1] == u:
                                        for y in range(L):
                                            out[w] = seg[y]; w += 1
                                t[:] = out
                                for z in range(n):
                                    pos[t[z]] = z
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
    return t


# ------------------------------------------------------------------ D-E operator
@njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


@njit(cache=True)
def _k_smallest(vals, L, k, out):
    """Indices of the k smallest vals[0:L], ascending (ties: lower index first)."""
    m = 0
    for e in range(L):
        v = vals[e]
        if m < k:
            p = m; m += 1
        elif v < vals[out[m - 1]]:
            p = m - 1
        else:
            continue
        while p > 0 and v < vals[out[p - 1]]:
            out[p] = out[p - 1]; p -= 1
        out[p] = e
    return m


@njit(cache=True)
def de_operator(tour, D, D2, NN, fr, w1, re, max_st, gap):
    n = tour.shape[0]
    # 1) remove spaced segments; number of segments ~ fr * n / average segment length
    k_seg = max(1, int(np.floor(fr * n / ((max_st + 1) / 2.0) + 0.5)))
    removed = np.zeros(n, np.bool_)
    blocked = np.zeros(n, np.bool_)
    rem = np.empty(n, np.int64); n_rem = 0
    buf = gap + 1
    seg = 0; tries = 0
    while seg < k_seg and tries < 10 * n:
        tries += 1
        max_len = min(max_st, n - n_rem - 3)
        if max_len < 1:
            break
        L = np.random.randint(1, max_len + 1)
        start = np.random.randint(0, n)
        ok = True
        for q in range(L):
            if removed[(start + q) % n]:
                ok = False; break
        if ok:
            for q in range(-buf, L + buf):
                if blocked[(start + q) % n]:
                    ok = False; break
        if not ok:
            continue
        seg += 1
        for q in range(L):
            idx = (start + q) % n
            removed[idx] = True
            rem[n_rem] = tour[idx]; n_rem += 1
        for q in range(-buf, L + buf):
            blocked[(start + q) % n] = True
    if n_rem == 0:                                   # fallback: scattered nodes
        kn = min(max(1, int(np.floor(fr * n + 0.5))), max(1, n - 3))
        perm = np.random.permutation(n)[:kn]
        for q in range(kn):
            removed[perm[q]] = True
            rem[n_rem] = tour[perm[q]]; n_rem += 1
    t = np.empty(n, np.int64); L = 0
    for i in range(n):
        if not removed[i]:
            t[L] = tour[i]; L += 1
    # 2) kick: small rotation
    if L > 2:
        r = np.random.randint(1, L)
        tmp = np.concatenate((t[r - 1:L], t[:r - 1]))
        t[:L] = tmp
    # 3) reinsert hardest-first with the centroid shortlist
    u = 1.0 - w1
    sc = np.empty(n, np.float64)
    top = np.empty(max(2, re) + 2, np.int64)
    k0 = min(max(2, re), L)
    H = np.empty(n_rem, np.float64)
    for q in range(n_rem):                           # hardness = best detour among k0 centroid edges
        r = rem[q]
        for e in range(L):
            a = t[e]; b = t[(e + 1) % L]
            sc[e] = w1 * D2[r, a] + u * D2[r, b] - w1 * u * D2[a, b]
        m = _k_smallest(sc, L, k0, top)
        best = np.inf
        for z in range(m):
            a = t[top[z]]; b = t[(top[z] + 1) % L]
            best = min(best, D[r, a] + D[r, b] - D[a, b])
        H[q] = best
    if fr > 0.2:
        ktop = re
    elif fr > 0.1:
        ktop = 2
    else:
        ktop = 1
    order = np.argsort(-H, kind="mergesort")
    for oq in range(n_rem):
        r = rem[order[oq]]
        if L < 2:
            t[L] = r; L += 1
            continue
        for e in range(L):
            a = t[e]; b = t[(e + 1) % L]
            sc[e] = w1 * D2[r, a] + u * D2[r, b] - w1 * u * D2[a, b]
        m = _k_smallest(sc, L, min(ktop, L), top)
        be = top[0]; best = np.inf
        for z in range(m):
            a = t[top[z]]; b = t[(top[z] + 1) % L]
            dl = D[r, a] + D[r, b] - D[a, b]
            if dl < best:
                best = dl; be = top[z]
        for i in range(L, be + 1, -1):               # insert after position be
            t[i] = t[i - 1]
        t[be + 1] = r
        L += 1
    # 4) local search
    out = local_search(t[:L].copy(), D, NN)
    return out, tour_cost(out, D)


# ------------------------------------------------------------------ one run
def solve(D, cfg=Config(), seed=1, verbose=False):
    rng = np.random.default_rng(seed)
    seed_numba(seed)
    n = D.shape[0]
    D2 = D ** 2
    NN = np.argsort(D + np.diag(np.full(n, np.inf)), axis=1)[:, :cfg.nn_k].astype(np.int64)
    tiles = []
    for i in range(cfg.rounds):
        t = domino_construct(n, cfg.pl, D, rng) if i == 0 else rng.permutation(n)
        if len(np.unique(t)) != n:
            t = rng.permutation(n)
        t = local_search(t.astype(np.int64), D, NN)
        tiles.append([t, tour_cost(t, D)])
    tiles.sort(key=lambda z: z[1])
    t0 = time.time()
    for it in range(1, cfg.max_it + 1):
        fr = rng.uniform(cfg.ruin_min, cfg.ruin_max) if cfg.ruin_mode == "random" else cfg.remove_rate
        for tile in tiles:
            best_t, best_c = None, np.inf
            for _ in range(cfg.rounds):
                nt, nc = de_operator(tile[0], D, D2, NN, fr, cfg.w1, cfg.k - 1, cfg.max_st, cfg.gap)
                if nc < best_c:
                    best_t, best_c = nt, nc
            if best_c < tile[1]:
                tile[0], tile[1] = best_t, best_c
        tiles.sort(key=lambda z: z[1])
        if verbose and it % 100 == 0:
            print(f"it {it} best {tiles[0][1]:.0f} ({time.time() - t0:.1f}s)", flush=True)
    return dict(best=tiles[0][1], tour=tiles[0][0], secs=time.time() - t0)


# ------------------------------------------------------------------ several independent runs
def solve_multi(D, cfg=Config(), n_runs=5, first_seed=1, verbose=True):
    """Runs stagnate after a few hundred iterations, so independent runs
    (different seeds) reach the optimum far more reliably than one long run."""
    t0, runs, best = time.time(), [], None
    for k in range(n_runs):
        r = solve(D, cfg, seed=first_seed + k)
        runs.append(r["best"])
        if best is None or r["best"] < best["best"]:
            best = r
        if verbose:
            print(f"run {k + 1}/{n_runs} (seed {first_seed + k}): {r['best']:.0f} in {r['secs']:.1f}s", flush=True)
    return dict(best, runs=runs, total_secs=time.time() - t0)


# ------------------------------------------------------------------ run
TSP_FILE = "a280.tsp"   # used when no .tsp file is given on the command line (e.g. in Jupyter)

if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if a.lower().endswith(".tsp")]   # Jupyter adds its own arguments
    D = read_tsplib(args[0] if args else TSP_FILE)
    r = solve_multi(D, Config(), n_runs=5)
    print(f"best {r['best']:.0f} | runs {[int(x) for x in r['runs']]} | {r['total_secs']:.1f}s total")
