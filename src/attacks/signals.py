"""Sinais que os ataques extraem da saída do modelo (o que a API devolve ao atacante).

O atacante caixa-preta envia (x, y) e recebe o vetor de probabilidades p = softmax(z). Todos os ataques
deste projeto são funções de p e do rótulo correto y. Aqui calculamos, para **todos os modelos e todos os
exemplos de uma vez**, os sinais usados por eles. Entrada: logits de formato (K, N, C), com K modelos,
N exemplos e C classes, e rótulos y de formato (N,).

Todas as contas são feitas em escala logarítmica para evitar problemas numéricos com probabilidades
muito próximas de 0 ou de 1, comuns em modelos sobreajustados.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """log p_i = z_i - log(sum_j e^{z_j}), de forma estável."""
    logits = logits.astype(np.float64)
    return logits - logsumexp(logits, axis=-1, keepdims=True)


def _true_class(arr: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Seleciona arr[..., y_i] para cada exemplo i (arr tem formato (K, N, C))."""
    idx = np.broadcast_to(y[None, :, None], arr.shape[:-1] + (1,))
    return np.take_along_axis(arr, idx, axis=-1)[..., 0]


def true_class_loss(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Perda de entropia cruzada de cada exemplo: -log p_y. Formato (K, N)."""
    return -_true_class(log_softmax(logits), y)


def confidence(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Probabilidade atribuída à classe correta, p_y. Formato (K, N)."""
    return np.exp(-true_class_loss(logits, y))


def scaled_logit(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logit escalado do LiRA: φ = log(p_y / (1 - p_y)). Formato (K, N).

    Carlini et al. (2022) mostram que, ao contrário da perda ou de p_y, esse valor tem distribuição
    aproximadamente **gaussiana** entre modelos treinados com ou sem o exemplo, o que justifica ajustar
    gaussianas a ele. Calculado como z_y - logsumexp(z_j, j != y), que é igual a log p_y - log(1 - p_y),
    mas não perde precisão quando p_y ≈ 1.
    """
    logits = logits.astype(np.float64)
    z_y = _true_class(logits, y)
    others = logits.copy()
    idx = np.broadcast_to(y[None, :, None], logits.shape[:-1] + (1,))
    np.put_along_axis(others, idx, -np.inf, axis=-1)  # remove a classe correta da soma
    return z_y - logsumexp(others, axis=-1)


def modified_entropy(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Entropia modificada de Song & Mittal (2021). Formato (K, N).

        Mentr(p, y) = -(1 - p_y) log(p_y) - sum_{i != y} p_i log(1 - p_i)

    É pequena quando o modelo está confiante **e certo**, e grande quando está confiante e errado.
    A entropia comum não distingue esses dois casos. Membros tendem a ter Mentr menor.
    """
    logp = log_softmax(logits)
    p = np.exp(logp)
    log1mp = np.log1p(-np.clip(p, 0.0, 1.0 - 1e-12))  # log(1 - p_i), estável
    p_y, logp_y = _true_class(p, y), _true_class(logp, y)
    log1mp_y = _true_class(log1mp, y)
    sum_wrong = (p * log1mp).sum(axis=-1) - p_y * log1mp_y  # soma só sobre i != y
    return -(1.0 - p_y) * logp_y - sum_wrong


def compute_all(logits: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Calcula todos os sinais usados pelos ataques, para os K modelos.

    Processa um modelo por vez para não estourar a memória (as contas intermediárias usam float64).
    """
    per_model = []
    for k in range(len(logits)):
        lk = logits[k : k + 1]
        loss = true_class_loss(lk, y)
        per_model.append({
            "loss": loss,
            "confidence": np.exp(-loss),
            "mentr": modified_entropy(lk, y),
            "phi": scaled_logit(lk, y),
            "log_probs": log_softmax(lk).astype(np.float32),  # vetor completo, para o ataque de Shokri
        })
    return {name: np.concatenate([m[name] for m in per_model]) for name in per_model[0]}
