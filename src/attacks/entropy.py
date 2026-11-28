"""Ataques por limiar de confiança e de entropia modificada: Song & Mittal, 2021.

*Systematic Evaluation of Privacy Risks of Machine Learning Models* (USENIX Security 2021).

Ideia: em vez de treinar um classificador de ataque, basta comparar uma medida da saída do modelo com um
limiar. Song & Mittal mostram que ataques assim, bem calibrados, são tão fortes quanto os de Shokri et al.

* **Confiança:** p_y alta → membro.
* **Entropia modificada (Mentr):** Mentr baixa → membro. Diferente da confiança, a Mentr também usa as
  probabilidades das classes erradas (ver ``signals.modified_entropy``).

Como no artigo original, o limiar é **por classe**: algumas classes são naturalmente mais fáceis e têm
confiança alta mesmo para não membros. Os limiares τ_c são escolhidos nos shadow models (cujos membros o
atacante conhece) e a pontuação final é a distância ao limiar da classe do exemplo.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def class_thresholds(values: np.ndarray, is_member: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Para cada classe c, o limiar τ_c que maximiza a acurácia balanceada (regra: valor ≥ τ_c → membro).

    Recebe dados de shadow models: valores do sinal, membro sim/não e a classe de cada exemplo.
    """
    tau = np.full(n_classes, np.median(values))
    for c in range(n_classes):
        sel = labels == c
        if is_member[sel].all() or not is_member[sel].any():
            continue  # sem membros e não membros nessa classe, mantém o limiar global
        fpr, tpr, thr = roc_curve(is_member[sel], values[sel])
        best = np.argmax(tpr - fpr)  # tpr - fpr = 2·(acurácia balanceada) - 1
        tau[c] = thr[best] if np.isfinite(thr[best]) else values[sel].max()
    return tau


def _threshold_attack(signal: np.ndarray, y, keep, target, shadows) -> np.ndarray:
    """Pontuação = sinal do alvo - limiar da sua classe (limiares calibrados nos shadow models)."""
    n_classes = int(y.max()) + 1
    values = signal[shadows].ravel()
    is_member = keep[shadows].ravel()
    labels = np.tile(y, len(shadows))
    tau = class_thresholds(values, is_member, labels, n_classes)
    return signal[target] - tau[y]


def confidence_attack(sig: dict, y, keep, target: int, shadows: list[int]) -> np.ndarray:
    return _threshold_attack(sig["confidence"], y, keep, target, shadows)


def mentr_attack(sig: dict, y, keep, target: int, shadows: list[int]) -> np.ndarray:
    return _threshold_attack(-sig["mentr"], y, keep, target, shadows)  # sinal negado: maior = membro
