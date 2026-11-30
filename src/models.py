"""Arquiteturas dos modelos-alvo.

* **Purchase-100:** MLP 600 → 1024 → 512 → 256 → 128 → 100 com ativação Tanh, a arquitetura usada nos
  trabalhos clássicos de membership inference (Shokri et al., 2017; Nasr et al., 2018).
* **CIFAR-10:** uma única camada linear sobre as features ScatterNet já normalizadas
  (Tramèr & Boneh, 2021). Ver ``docs/decisoes.md``.

Os dois modelos só têm camadas ``nn.Linear``, todas compatíveis com o *ghost clipping* do Opacus.

``dropout`` (padrão 0, sem dropout) só é usado no experimento das defesas sem garantia formal
(``scripts/run_defenses.py``): na MLP, depois de cada ativação; no modelo linear, na entrada. O dropout só
age no treino; na hora de responder às consultas (``model.eval()``) ele fica desligado.
"""

from __future__ import annotations

import torch.nn as nn


def make_mlp(n_features: int = 600, n_classes: int = 100, dropout: float = 0.0) -> nn.Module:
    sizes = [n_features, 1024, 512, 256, 128]
    layers: list[nn.Module] = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(d_in, d_out), nn.Tanh()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(sizes[-1], n_classes))
    return nn.Sequential(*layers)


def make_linear(n_features: int, n_classes: int, dropout: float = 0.0) -> nn.Module:
    linear = nn.Linear(n_features, n_classes)
    return nn.Sequential(nn.Dropout(dropout), linear) if dropout > 0 else linear


def make_model(arch: str, n_features: int, n_classes: int, dropout: float = 0.0) -> nn.Module:
    if arch == "mlp":
        return make_mlp(n_features, n_classes, dropout)
    if arch == "linear":
        return make_linear(n_features, n_classes, dropout)
    raise ValueError(f"Arquitetura desconhecida: {arch}")
