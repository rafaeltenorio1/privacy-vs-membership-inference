"""LiRA, ataque de razão de verossimilhança (*Likelihood Ratio Attack*): Carlini et al., 2022.

*Membership Inference Attacks From First Principles* (IEEE S&P 2022). É o ataque mais forte deste estudo.

Ideia: alguns exemplos são "fáceis" (todo modelo acerta com confiança, membro ou não) e outros são
"difíceis". Um limiar único, como nos ataques anteriores, trata todos igual. O LiRA faz um **teste de
hipótese por exemplo**: compara a saída do alvo para (x, y) com a distribuição dessa mesma saída em shadow
models que **treinaram** com (x, y) (modelos IN) e que **não treinaram** (modelos OUT).

Passos, para cada exemplo (x, y):
1. Calcula o logit escalado φ = log(p_y / (1 - p_y)) em cada shadow model (ver ``signals.scaled_logit``).
2. Ajusta uma gaussiana aos valores dos modelos IN, N(μ_in, σ_in²), e outra aos dos modelos OUT,
   N(μ_out, σ_out²).
3. **Online:** pontuação = log N(φ_alvo; μ_in, σ_in²) - log N(φ_alvo; μ_out, σ_out²), a razão de
   verossimilhança "membro vs. não membro".
   **Offline:** usa só os modelos OUT (não exige treinar modelos com o exemplo consultado):
   pontuação = (φ_alvo - μ_out) / σ_out. Quanto mais acima da distribuição OUT, mais provável ser membro
   (teste unilateral).

Com poucos shadow models (aqui, 15), estimar a variância de cada exemplo é ruidoso. Seguindo a
recomendação do artigo, usamos uma **variância global** (a mediana dos desvios por exemplo).

Detalhe importante da versão online com K pequeno: cada exemplo é membro de exatamente K/2 modelos. Se o
alvo contém o exemplo, sobram 7 modelos IN e 8 OUT entre os 15 shadows; se não contém, sobram 8 IN e 7 OUT.
Essa assimetria, sozinha, empurra a pontuação dos membros para baixo (μ estimada com menos modelos é mais
ruidosa, e a razão de verossimilhança penaliza isso), e a AUC fica abaixo de 0,5 mesmo sem vazamento algum.
Por isso, antes de ajustar as gaussianas, **descartamos ao acaso um modelo do grupo maior**, para que IN e
OUT tenham o mesmo tamanho em todo exemplo (ver ``docs/decisoes.md``). Com 256 shadows, como no artigo,
o efeito é desprezível; com 15, não.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _masked_stats(phi: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Média por exemplo e desvio global (mediana dos desvios por exemplo) de phi onde mask é True."""
    n = mask.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(mask, phi, 0.0).sum(axis=0) / n  # NaN se não há modelo nesse grupo
        var = np.where(mask, (phi - mean) ** 2, 0.0).sum(axis=0) / (n - 1)
    std_global = float(np.sqrt(np.nanmedian(np.where(n >= 2, var, np.nan))))
    return mean, std_global


def _balanced_masks(keep_shadows: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Máscaras IN e OUT com o mesmo número de modelos em cada exemplo.

    Para cada exemplo, mantém min(n_in, n_out) modelos de cada grupo, escolhidos ao acaso.
    """
    n_in = keep_shadows.sum(axis=0)
    m = np.minimum(n_in, len(keep_shadows) - n_in)
    r = np.random.default_rng(seed).random(keep_shadows.shape)
    # Posição aleatória de cada modelo dentro do seu grupo (0, 1, 2, ...); fica com as m primeiras.
    rank_in = np.where(keep_shadows, r, np.inf).argsort(axis=0).argsort(axis=0)
    rank_out = np.where(~keep_shadows, r, np.inf).argsort(axis=0).argsort(axis=0)
    return keep_shadows & (rank_in < m), ~keep_shadows & (rank_out < m)


def offline(sig: dict, y, keep, target: int, shadows: list[int]) -> np.ndarray:
    phi = sig["phi"][shadows]
    mu_out, std_out = _masked_stats(phi, ~keep[shadows])
    return (sig["phi"][target] - mu_out) / (std_out + 1e-30)


def online(sig: dict, y, keep, target: int, shadows: list[int]) -> np.ndarray:
    phi = sig["phi"][shadows]
    mask_in, mask_out = _balanced_masks(keep[shadows], seed=target)
    mu_in, std_in = _masked_stats(phi, mask_in)
    mu_out, std_out = _masked_stats(phi, mask_out)
    phi_t = sig["phi"][target]
    score = norm.logpdf(phi_t, mu_in, std_in + 1e-30) - norm.logpdf(phi_t, mu_out, std_out + 1e-30)
    # Com K pequeno (perfil quick), um exemplo pode ficar sem nenhum modelo IN ou OUT entre os shadows.
    # Nesse caso, cai para a versão offline (ou 0 se nem isso for possível).
    missing = ~np.isfinite(score)
    if missing.any():
        fallback = np.nan_to_num(offline(sig, y, keep, target, shadows), nan=0.0)
        score[missing] = fallback[missing]
    return score
