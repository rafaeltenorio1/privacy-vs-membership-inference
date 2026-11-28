"""Ataque por limiar de perda (*loss threshold*): Yeom et al., 2018.

*Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting* (IEEE CSF 2018).

Ideia: o modelo foi otimizado para ter perda baixa **nos exemplos de treino**. Se a perda de (x, y) for
menor que um limiar τ, o atacante diz "membro". Quanto maior a diferença entre a perda de treino e a de
teste (sobreajuste), melhor o ataque funciona. É o ataque mais simples possível e serve de linha de base.

Aqui devolvemos a pontuação ``-perda`` (maior = mais provável que seja membro). O limiar τ é escolhido
depois, com shadow models (ver ``src/evaluate.py``), nunca com os membros reais do alvo.
"""

from __future__ import annotations

import numpy as np


def attack(sig: dict, y: np.ndarray, keep: np.ndarray, target: int, shadows: list[int]) -> np.ndarray:
    return -sig["loss"][target]
