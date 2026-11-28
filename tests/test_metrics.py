"""Testes das métricas em casos com resposta conhecida."""

import numpy as np

from src.metrics import (
    attack_metrics,
    balanced_eval_set,
    clopper_pearson,
    eps_at_threshold,
    eps_lower_bounds,
)


def test_perfect_attack():
    labels = np.array([1] * 500 + [0] * 500)
    scores = labels + 0.0
    m = attack_metrics(scores, labels, acc_threshold=0.5, eps_threshold=0.5, delta=1e-5)
    assert m["auc"] == 1.0 and m["balanced_acc"] == 1.0
    assert m["tpr_at_1fpr"] == 1.0 and m["tpr_at_01fpr"] == 1.0


def test_random_attack_has_no_leakage():
    rng = np.random.default_rng(0)
    labels = np.array([1] * 5000 + [0] * 5000)
    scores = rng.random(10000)
    m = attack_metrics(scores, labels, acc_threshold=0.5, eps_threshold=0.5, delta=1e-5)
    assert abs(m["auc"] - 0.5) < 0.03
    assert abs(m["balanced_acc"] - 0.5) < 0.03
    assert m["tpr_at_1fpr"] < 0.03
    assert m["eps_empirical"] < 0.1


def test_clopper_pearson_contains_proportion_and_handles_extremes():
    lo, hi = clopper_pearson(np.array([0, 50, 100]), 100)
    assert lo[0] == 0.0 and hi[2] == 1.0
    assert lo[1] < 0.5 < hi[1]
    assert 0.0 < hi[0] < 0.04  # 0 sucessos em 100: limite superior ~3,6%


def test_eps_bound_is_below_point_estimate():
    # TPR = 90%, FPR = 10% em 1000 + 1000 exemplos: estimativa pontual ln(9) ≈ 2,2
    eps = eps_lower_bounds(np.array([900]), np.array([100]), 1000, 1000, delta=0.0)[0]
    assert 1.5 < eps < np.log(9)


def test_eps_never_exceeds_theory_for_a_dp_mechanism():
    """Resposta aleatória com ε = 1 (mecanismo ε-DP clássico): o ε empírico não pode passar de 1."""
    rng = np.random.default_rng(0)
    eps_true, n = 1.0, 20000
    labels = np.array([1] * n + [0] * n)
    p_truth = np.exp(eps_true) / (1 + np.exp(eps_true))  # diz a verdade com prob. e^ε / (1 + e^ε)
    scores = np.where(rng.random(2 * n) < p_truth, labels, 1 - labels).astype(float)
    eps_emp = eps_at_threshold(scores, labels, threshold=0.5, delta=0.0)
    assert 0.8 < eps_emp <= eps_true


def test_balanced_eval_set_has_equal_groups():
    is_member = np.array([True] * 70 + [False] * 30)
    idx = balanced_eval_set(is_member, seed=0)
    assert is_member[idx].sum() == 30 and (~is_member[idx]).sum() == 30
