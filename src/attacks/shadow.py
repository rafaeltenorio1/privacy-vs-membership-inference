"""Ataque com shadow models e classificador de ataque: Shokri et al., 2017.

*Membership Inference Attacks Against Machine Learning Models* (IEEE S&P 2017). Foi o primeiro ataque
de membership inference contra modelos de ML.

Ideia:
1. O atacante treina **shadow models** que imitam o alvo (mesma arquitetura e mesmo procedimento) em
   dados que ele controla, então sabe quem é membro de cada shadow model.
2. Consulta os shadow models nos seus membros e não membros e monta um dataset
   "vetor de saída → membro sim/não".
3. Treina um **classificador de ataque** nesse dataset (um por classe, como no artigo original) e o
   aplica às saídas do modelo-alvo.

Diferenças em relação ao artigo original (registradas em ``docs/decisoes.md``):
* os shadow models são os mesmos K-1 modelos usados pelo LiRA (usamos ``n_shadow`` deles);
* o classificador de ataque é uma regressão logística sobre o vetor de log-probabilidades, em vez de
  uma rede neural pequena. É mais rápido e, no nosso cenário, tem desempenho parecido.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

N_SHADOW = 4  # quantos shadow models alimentam o classificador de ataque
MIN_LOG_PROB = -30.0  # corta log-probabilidades muito negativas (são só "≈ 0")


def attack(sig: dict, y, keep, target: int, shadows: list[int], n_shadow: int = N_SHADOW) -> np.ndarray:
    used = shadows[:n_shadow]
    feats = np.maximum(sig["log_probs"], MIN_LOG_PROB)  # (K, N, C)
    scores = np.zeros(len(y))
    for c in np.unique(y):
        sel = np.flatnonzero(y == c)
        X_train = feats[used][:, sel].reshape(-1, feats.shape[-1])
        m_train = keep[used][:, sel].ravel()
        if m_train.all() or not m_train.any():
            scores[sel] = 0.5
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        # Problemas pequenos ficam ~18x mais rápidos com 1 thread de BLAS (sem custo de sincronização).
        with warnings.catch_warnings(), threadpool_limits(1):
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X_train, m_train)
        scores[sel] = clf.predict_proba(feats[target, sel])[:, 1]  # probabilidade de ser membro
    return scores
