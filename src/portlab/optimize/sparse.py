"""Cardinality-constrained (K-sparse) maximum-Sharpe portfolios.

The ordinary maximum-Sharpe problem spreads weight over every asset
the tangency solution touches. Many investors instead want the best
portfolio that holds at most K names. That is a mixed-integer
problem: choose the subset and the weights together.

Method: the scale-invariance reformulation of the Sharpe ratio.
With excess returns e = mu - rf and covariance S, maximising the
Sharpe ratio over long-only weights w with support size at most K
is equivalent to the MIQP

    min  y' S y
    s.t. e' y = 1,  y >= 0,  y_i <= z_i / e_i,  sum z <= K,
         z binary,

over assets with positive excess return only (a long-only
maximum-Sharpe portfolio never holds a negative-excess asset), with
w = y / sum(y) at the optimum. The bound y_i <= 1 / e_i is the tight
big-M implied by e' y = 1 and y >= 0.

Solvers: with ``solver="scip"`` (the default under ``"auto"`` when
PySCIPOpt is installed) the MIQP is solved by branch-and-bound and
the result carries its certification status. With
``solver="heuristic"`` (or when SCIP is unavailable) a greedy
forward-add plus one-swap local search is used instead.

Every result reports its own status, because the distinction is the
point:

- ``"optimal"``: proven optimal, gap 0.
- ``"best_known"``: the best solution the MIP solver found before
  its time limit, with the remaining ``gap`` reported; not proven.
- ``"heuristic"``: produced by the greedy search; no gap exists.

References: Lin, Lai and Li (2024), "A Globally Optimal Portfolio
for m-Sparse Sharpe Ratio Maximization"; Bertsimas and Cory-Wright
(2022), "A Scalable Algorithm for Sparse Portfolio Selection".
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

__all__ = ["sparse_max_sharpe"]


def _tangency(ex: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray,
                                                         float]:
    """Continuous long-only maximum-Sharpe weights on one subset."""
    from scipy.optimize import minimize

    n = len(ex)
    if n == 1:
        return np.ones(1), float(ex[0] / np.sqrt(cov[0, 0]))

    def neg_sharpe(w: np.ndarray) -> float:
        var = float(w @ cov @ w)
        return -float(ex @ w) / np.sqrt(var) if var > 0 else 0.0

    res = minimize(neg_sharpe, np.full(n, 1.0 / n), method="SLSQP",
                   bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq",
                                 "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0.0, None)
    w = w / w.sum()
    var = float(w @ cov @ w)
    return w, float(ex @ w) / np.sqrt(var) if var > 0 else 0.0


def _heuristic(ex: np.ndarray, cov: np.ndarray, k: int) -> list[int]:
    """Greedy forward-add, then one-swap local search."""
    n = len(ex)

    def subset_sharpe(sel: list[int]) -> float:
        idx = np.array(sel)
        return _tangency(ex[idx], cov[np.ix_(idx, idx)])[1]

    sel: list[int] = []
    while len(sel) < k:
        best_i, best_s = None, -np.inf
        for i in range(n):
            if i in sel:
                continue
            s = subset_sharpe(sel + [i])
            if s > best_s:
                best_i, best_s = i, s
        sel.append(best_i)
    improved = True
    while improved:
        improved = False
        base = subset_sharpe(sel)
        for out_i in list(sel):
            for in_i in range(n):
                if in_i in sel:
                    continue
                trial = [x for x in sel if x != out_i] + [in_i]
                if subset_sharpe(trial) > base + 1e-10:
                    sel, improved = trial, True
                    break
            if improved:
                break
    return sel


def _scip(ex: np.ndarray, cov: np.ndarray, k: int,
          time_limit: float) -> tuple[list[int], np.ndarray, str,
                                      float | None]:
    """Exact MIQP via SCIP. Returns (selected, y, status, gap)."""
    from pyscipopt import Model, quicksum

    m = len(ex)
    big_m = 1.0 / ex
    model = Model("sparse_sharpe")
    model.hideOutput()
    model.setParam("limits/time", float(time_limit))
    model.setParam("limits/gap", 0.0)
    y = [model.addVar(lb=0.0, ub=big_m[i], name=f"y{i}")
         for i in range(m)]
    z = [model.addVar(vtype="B", name=f"z{i}") for i in range(m)]
    for i in range(m):
        model.addCons(y[i] <= big_m[i] * z[i])
    model.addCons(quicksum(z) <= k)
    model.addCons(quicksum(ex[i] * y[i] for i in range(m)) == 1.0)
    t = model.addVar(lb=0.0, name="t")
    model.addCons(quicksum(cov[i, j] * y[i] * y[j]
                           for i in range(m) for j in range(m)) <= t)
    model.setObjective(t, "minimize")
    model.optimize()
    status = model.getStatus()
    if model.getNSols() == 0:
        raise RuntimeError(f"SCIP found no solution (status "
                           f"{status})")
    yv = np.array([model.getVal(v) for v in y])
    zv = np.array([model.getVal(v) for v in z])
    sel = [int(i) for i in np.where(zv > 0.5)[0]]
    if status == "optimal":
        return sel, yv, "optimal", 0.0
    return sel, yv, "best_known", float(model.getGap())


def sparse_max_sharpe(mu: pd.Series, cov: pd.DataFrame, k: int,
                      rf: float = 0.0, solver: str = "auto",
                      time_limit: float = 300.0) -> dict:
    """Best long-only portfolio of at most ``k`` assets by Sharpe.

    Parameters
    ----------
    mu : expected returns, indexed by asset (any consistent
        annualisation, shared with ``cov``).
    cov : covariance matrix over the same assets.
    k : maximum number of holdings.
    rf : risk-free rate in the same units as ``mu``.
    solver : ``"auto"`` (SCIP when PySCIPOpt is installed, else the
        heuristic), ``"scip"`` or ``"heuristic"``.
    time_limit : seconds for the MIP solver.

    Returns
    -------
    dict with ``weights`` (Series over the selected assets, summing
    to 1), ``sharpe``, ``status`` (``"optimal"``, ``"best_known"``
    or ``"heuristic"``), ``gap`` (0.0 when optimal, the MIP gap
    when best known, None for the heuristic), ``solver_used``,
    ``n_candidates``, ``unconstrained_sharpe`` and ``retention``
    (the sparse Sharpe as a fraction of the unconstrained one).
    """
    t0 = time.time()
    assets = list(mu.index)
    ex_all = (mu - rf).astype(float)
    cand = [a for a in assets if ex_all[a] > 0]
    if not cand:
        raise ValueError("no asset has a positive excess return over "
                         "rf; the maximum-Sharpe portfolio is empty")
    if k < 1:
        raise ValueError("k must be at least 1")
    ex = ex_all[cand].to_numpy(dtype=float)
    c = cov.loc[cand, cand].to_numpy(dtype=float)

    _, sharpe_unc = _tangency(ex, c)

    use_scip = solver == "scip" or (
        solver == "auto" and _scip_available())
    if solver == "scip" and not _scip_available():
        raise ImportError("solver='scip' requires PySCIPOpt")

    sel: list[int]
    status: str
    gap: float | None
    solver_used: str
    if k >= len(cand):
        w_all, _ = _tangency(ex, c)
        sel = [int(i) for i in np.where(w_all > 1e-10)[0]]
        status, gap, solver_used = "optimal", 0.0, "tangency"
        w_sel = w_all[sel]
    elif use_scip:
        sel, yv, status, gap = _scip(ex, c, k, time_limit)
        w = yv / yv.sum()
        w_sel = w[sel]
        solver_used = "scip"
    else:
        sel = _heuristic(ex, c, k)
        status, gap, solver_used = "heuristic", None, "heuristic"
        w_sel = None

    idx = np.array(sel)
    if w_sel is None:
        w_sel, _ = _tangency(ex[idx], c[np.ix_(idx, idx)])
    w_sel = np.clip(w_sel, 0.0, None)
    w_sel = w_sel / w_sel.sum()
    sub = c[np.ix_(idx, idx)]
    sharpe = float(ex[idx] @ w_sel / np.sqrt(w_sel @ sub @ w_sel))
    weights = pd.Series(w_sel, index=[cand[i] for i in sel],
                        name="weight")
    weights = weights[weights > 0].sort_values(ascending=False)
    return {
        "weights": weights,
        "sharpe": sharpe,
        "status": status,
        "gap": gap,
        "solver_used": solver_used,
        "n_candidates": len(cand),
        "unconstrained_sharpe": float(sharpe_unc),
        "retention": sharpe / sharpe_unc if sharpe_unc > 0 else None,
        "seconds": round(time.time() - t0, 2),
    }


def _scip_available() -> bool:
    try:
        import pyscipopt  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False
