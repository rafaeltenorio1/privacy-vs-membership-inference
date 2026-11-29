"""Testes dos sinais e dos ataques com dados sintéticos de resposta conhecida."""

import numpy as np
from sklearn.metrics import roc_auc_score

from src.attacks import entropy, lira, loss
from src.attacks.signals import compute_all, modified_entropy, scaled_logit
from src.data import make_keep_matrix


def test_scaled_logit_matches_definition():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(2, 50, 5))
    y = rng.integers(0, 5, 50)
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    p_y = p[np.arange(2)[:, None], np.arange(50)[None, :], y[None, :]]
    assert np.allclose(scaled_logit(logits, y), np.log(p_y / (1 - p_y)))


def test_scaled_logit_is_finite_for_very_confident_models():
    logits = np.array([[[200.0, 0.0, 0.0]]])
    assert np.isfinite(scaled_logit(logits, np.array([0]))).all()


def test_modified_entropy_matches_definition():
    p = np.array([0.7, 0.2, 0.1])
    logits = np.log(p)[None, None, :]
    expected = -(1 - 0.7) * np.log(0.7) - (0.2 * np.log(0.8) + 0.1 * np.log(0.9))
    assert np.isclose(modified_entropy(logits, np.array([0]))[0, 0], expected)


def _synthetic(n_models=16, n=2000, shift=1.0, seed=0):
    """Modelos em que o logit da classe correta sobe `shift` quando o exemplo é membro.

    Cada exemplo tem uma "dificuldade" própria (deslocamento fixo), como em dados reais.
    """
    rng = np.random.default_rng(seed)
    keep = make_keep_matrix(n_models, n, seed)
    y = rng.integers(0, 10, n)
    difficulty = rng.normal(0, 3, n)
    logits = rng.normal(0, 1, (n_models, n, 10))
    logits[:, np.arange(n), y] += difficulty + shift * keep
    return compute_all(logits, y), y, keep


def test_attacks_detect_membership_signal_and_lira_beats_loss():
    sig, y, keep = _synthetic(shift=1.5)
    target, shadows = 0, list(range(1, 16))
    auc = {name: roc_auc_score(keep[target], fn(sig, y, keep, target, shadows))
           for name, fn in [("loss", loss.attack), ("mentr", entropy.mentr_attack),
                            ("lira_off", lira.offline), ("lira_on", lira.online)]}
    assert all(a > 0.55 for a in auc.values()), auc
    # Com dificuldades diferentes por exemplo, o teste por exemplo do LiRA deve vencer o limiar global.
    assert auc["lira_on"] > auc["loss"] + 0.05, auc
    assert auc["lira_off"] > auc["loss"] + 0.05, auc


def test_attacks_are_at_chance_without_signal():
    sig, y, keep = _synthetic(shift=0.0)
    for fn in [loss.attack, entropy.confidence_attack, lira.offline, lira.online]:
        auc = roc_auc_score(keep[0], fn(sig, y, keep, 0, list(range(1, 16))))
        assert abs(auc - 0.5) < 0.05


def test_lira_online_is_unbiased_without_signal():
    """Sem vazamento, a AUC média do LiRA online (todos os alvos) deve ser 0,5.

    Com o keep matrix balanceado, o alvo membro deixa 7 IN e 8 OUT nos shadows, e o não membro deixa 8 IN e
    7 OUT. Sem equalizar os grupos, isso sozinho dava AUC ≈ 0,49 (ver docs/decisoes.md).
    """
    sig, y, keep = _synthetic(n=20000, shift=0.0, seed=1)
    aucs = [roc_auc_score(keep[k], lira.online(sig, y, keep, k, [j for j in range(16) if j != k]))
            for k in range(16)]
    assert abs(np.mean(aucs) - 0.5) < 0.004, np.mean(aucs)
