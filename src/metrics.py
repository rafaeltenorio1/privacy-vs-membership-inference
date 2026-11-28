"""Métricas de sucesso do ataque e o ε empírico.

Convenção: ``scores`` é a pontuação do ataque (maior = "acho que é membro") e ``labels`` é a verdade
(1 = membro, 0 = não membro). Um limiar t transforma a pontuação em decisão: membro se score ≥ t.

* **TPR** (taxa de verdadeiros positivos): fração dos membros que o ataque acerta.
* **FPR** (taxa de falsos positivos): fração dos não membros que o ataque acusa por engano.
* **AUC:** área sob a curva ROC (TPR × FPR para todos os limiares). 0,5 = chute; 1 = perfeito.
* **TPR @ FPR baixo** (1% e 0,1%): quantos membros o ataque identifica **com confiança**, ou seja,
  errando quase nunca. Carlini et al. (2022) mostram que a AUC sozinha engana: um ataque pode ter AUC
  alta acertando "um pouco melhor que o acaso" em todo mundo, sem identificar ninguém com segurança.
* **Acurácia balanceada:** média entre TPR e (1 - FPR) para um limiar escolhido.

ε empírico
----------
Se um treino é (ε, δ)-DP, **qualquer** ataque de membership inference satisfaz

    TPR ≤ e^ε · FPR + δ    e    (1 - FPR) ≤ e^ε · (1 - TPR) + δ.

Logo, observar um ataque com certo (TPR, FPR) prova que ε ≥ ln((TPR - δ) / FPR): é um **limite
inferior** para o verdadeiro ε. Como TPR e FPR são estimados com amostras finitas, usamos o intervalo de
Clopper–Pearson: o TPR mais baixo e o FPR mais alto compatíveis com os dados (confiança 95%). Assim o ε
empírico só é alto se o vazamento for estatisticamente claro (Jagielski et al., 2020; Nasr et al., 2021).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, roc_curve


def balanced_eval_set(is_member: np.ndarray, seed: int) -> np.ndarray:
    """Índices de um conjunto com o mesmo número de membros e não membros (base rate de 50%).

    Sorteia, entre os dois grupos, o maior para ficar com o tamanho do menor.
    """
    rng = np.random.default_rng(seed)
    members, nonmembers = np.flatnonzero(is_member), np.flatnonzero(~is_member)
    n = min(len(members), len(nonmembers))
    return np.sort(np.concatenate([rng.choice(members, n, replace=False), rng.choice(nonmembers, n, replace=False)]))


def tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, max_fpr: float) -> float:
    """Maior TPR entre os limiares com FPR ≤ max_fpr."""
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def best_balanced_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Limiar que maximiza a acurácia balanceada (usado nos dados de shadow models)."""
    fpr, tpr, thr = roc_curve(labels, scores)
    i = int(np.argmax(tpr - fpr))
    return float(thr[i]) if np.isfinite(thr[i]) else float(scores.max()) + 1.0


def balanced_accuracy(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    pred = scores >= threshold
    return 0.5 * (pred[labels == 1].mean() + (~pred[labels == 0]).mean())


# ---------------------------------------------------------------------------------------------------
# ε empírico
# ---------------------------------------------------------------------------------------------------
def clopper_pearson(k: np.ndarray, n: int, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo de confiança exato (Clopper–Pearson) para uma proporção k/n, com confiança 1 - alpha."""
    k = np.asarray(k, dtype=float)
    lo = np.where(k > 0, beta.ppf(alpha / 2, k, n - k + 1), 0.0)
    hi = np.where(k < n, beta.ppf(1 - alpha / 2, k + 1, n - k), 1.0)
    return lo, hi


def _counts_per_threshold(scores, labels, thresholds):
    """Para cada limiar t: quantos membros (TP) e não membros (FP) têm score ≥ t."""
    pos, neg = np.sort(scores[labels == 1]), np.sort(scores[labels == 0])
    tp = len(pos) - np.searchsorted(pos, thresholds, side="left")
    fp = len(neg) - np.searchsorted(neg, thresholds, side="left")
    return tp, fp, len(pos), len(neg)


def eps_lower_bounds(tp, fp, n_pos, n_neg, delta: float, alpha: float = 0.05):
    """ε empírico (limite inferior com confiança 1 - alpha) para cada par de contagens (TP, FP).

    Usa as duas desigualdades da DP (para a decisão "membro" e para a decisão "não membro") e fica com
    a maior. Valores ≤ 0 significam "nenhuma evidência de vazamento".
    """
    tpr_lo, _ = clopper_pearson(tp, n_pos, alpha)
    _, fpr_hi = clopper_pearson(fp, n_neg, alpha)
    tnr_lo, _ = clopper_pearson(n_neg - fp, n_neg, alpha)
    _, fnr_hi = clopper_pearson(n_pos - tp, n_pos, alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1 = np.log((tpr_lo - delta) / fpr_hi)
        e2 = np.log((tnr_lo - delta) / fnr_hi)
    eps = np.fmax(np.nan_to_num(e1, nan=-np.inf), np.nan_to_num(e2, nan=-np.inf))
    return np.maximum(eps, 0.0)


def candidate_thresholds(scores: np.ndarray, n: int = 2000) -> np.ndarray:
    return np.unique(np.quantile(scores, np.linspace(0, 1, n)))


def best_eps_threshold(scores, labels, delta: float, alpha: float = 0.05) -> float:
    """Limiar com o maior ε empírico. Deve ser escolhido em dados de shadow model, não no alvo:
    escolher o melhor de muitos limiares nos mesmos dados em que se mede inflaria o ε."""
    thr = candidate_thresholds(scores)
    tp, fp, n_pos, n_neg = _counts_per_threshold(scores, labels, thr)
    return float(thr[int(np.argmax(eps_lower_bounds(tp, fp, n_pos, n_neg, delta, alpha)))])


def eps_at_threshold(scores, labels, threshold: float, delta: float, alpha: float = 0.05) -> float:
    tp, fp, n_pos, n_neg = _counts_per_threshold(scores, labels, np.array([threshold]))
    return float(eps_lower_bounds(tp, fp, n_pos, n_neg, delta, alpha)[0])


# ---------------------------------------------------------------------------------------------------
# Resumo de um ataque contra um alvo
# ---------------------------------------------------------------------------------------------------
ROC_GRID = np.logspace(-5, 0, 200)  # FPRs em escala log, para guardar e desenhar as curvas ROC


def attack_metrics(scores, labels, acc_threshold: float, eps_threshold: float, delta: float) -> dict:
    fpr, tpr, _ = roc_curve(labels, scores)
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "balanced_acc": float(balanced_accuracy(scores, labels, acc_threshold)),
        "tpr_at_1fpr": tpr_at_fpr(fpr, tpr, 0.01),
        "tpr_at_01fpr": tpr_at_fpr(fpr, tpr, 0.001),
        "eps_empirical": eps_at_threshold(scores, labels, eps_threshold, delta),
        "roc_tpr": np.interp(ROC_GRID, fpr, tpr),  # curva ROC reamostrada na grade log
    }
