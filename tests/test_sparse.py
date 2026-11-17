"""Tests for portlab.optimize.sparse.sparse_max_sharpe.

Exactness anchors:
- With a diagonal covariance the optimal K-subset is known in
  closed form: weights within the subset are proportional to
  ex_i / var_i and the best subset is the top K by ex_i^2 / var_i.
- On a small random problem the SCIP result is checked against a
  brute-force enumeration of every subset, each solved by the
  continuous tangency QP.
- The heuristic is checked against the same brute force with a
  tolerance, and its status label is verified: a heuristic result
  must never claim to be optimal.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from portlab.optimize.sparse import _tangency, sparse_max_sharpe


def _inputs(mu, cov_diag=None, cov=None, rf=0.0):
    names = [f"A{i}" for i in range(len(mu))]
    mu_s = pd.Series(mu, index=names, dtype=float)
    if cov is None:
        cov = np.diag(cov_diag)
    cov_df = pd.DataFrame(cov, index=names, columns=names)
    return mu_s, cov_df


def test_diagonal_closed_form_heuristic():
    mu = [0.10, 0.08, 0.12, 0.05, 0.09, 0.04]
    var = [0.04, 0.02, 0.09, 0.01, 0.03, 0.05]
    mu_s, cov_df = _inputs(mu, cov_diag=var)
    res = sparse_max_sharpe(mu_s, cov_df, k=2, solver="heuristic")
    assert res["status"] == "heuristic"
    assert res["gap"] is None
    # top 2 by ex^2 / var: A1 (0.32) and A4 (0.27) -> indices 1, 4
    assert set(res["weights"].index) == {"A1", "A4"}
    w = res["weights"]
    assert w.sum() == pytest.approx(1.0)
    # weights proportional to ex / var within the subset
    ratio = (0.08 / 0.02) / (0.09 / 0.03)
    assert w["A1"] / w["A4"] == pytest.approx(ratio, rel=1e-4)
    expected_sharpe = np.sqrt(0.08**2 / 0.02 + 0.09**2 / 0.03)
    assert res["sharpe"] == pytest.approx(expected_sharpe, rel=1e-4)
    assert res["retention"] == pytest.approx(
        expected_sharpe / res["unconstrained_sharpe"], rel=1e-6)


def test_k_at_least_candidates_returns_tangency():
    mu = [0.10, 0.08, 0.12]
    var = [0.04, 0.02, 0.09]
    mu_s, cov_df = _inputs(mu, cov_diag=var)
    res = sparse_max_sharpe(mu_s, cov_df, k=5, solver="heuristic")
    assert res["status"] == "optimal"
    assert len(res["weights"]) == 3
    assert res["sharpe"] == pytest.approx(
        res["unconstrained_sharpe"], rel=1e-6)
    assert res["retention"] == pytest.approx(1.0)


def test_no_positive_excess_raises():
    mu_s, cov_df = _inputs([0.01, 0.02], cov_diag=[0.04, 0.04])
    with pytest.raises(ValueError):
        sparse_max_sharpe(mu_s, cov_df, k=1, rf=0.05,
                          solver="heuristic")


def _random_problem(seed=7, n=9):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    cov = a @ a.T / n + np.diag(rng.uniform(0.01, 0.05, n))
    mu = rng.uniform(0.02, 0.20, n)
    return _inputs(mu, cov=cov)


def _brute_force(mu_s, cov_df, k, rf=0.0):
    ex = (mu_s - rf).to_numpy()
    cov = cov_df.to_numpy()
    cand = [i for i in range(len(ex)) if ex[i] > 0]
    best = -np.inf
    for subset in itertools.combinations(cand, k):
        idx = np.array(subset)
        _, s = _tangency(ex[idx], cov[np.ix_(idx, idx)])
        best = max(best, s)
    return best


def test_heuristic_close_to_brute_force():
    mu_s, cov_df = _random_problem()
    res = sparse_max_sharpe(mu_s, cov_df, k=3, solver="heuristic")
    best = _brute_force(mu_s, cov_df, 3)
    assert res["sharpe"] <= best + 1e-6
    assert res["sharpe"] >= 0.95 * best
    assert len(res["weights"]) == 3
    assert res["weights"].sum() == pytest.approx(1.0)


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("pyscipopt"),
    reason="PySCIPOpt not installed")
def test_scip_matches_brute_force_and_certifies():
    mu_s, cov_df = _random_problem()
    res = sparse_max_sharpe(mu_s, cov_df, k=3, solver="scip",
                            time_limit=60)
    best = _brute_force(mu_s, cov_df, 3)
    assert res["status"] == "optimal"
    assert res["gap"] == 0.0
    assert res["sharpe"] == pytest.approx(best, rel=1e-4)
    assert len(res["weights"]) == 3
