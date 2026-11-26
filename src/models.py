"""Arquiteturas dos modelos-alvo.

* **Purchase-100:** MLP 600 → 1024 → 512 → 256 → 128 → 100 com ativação Tanh, a arquitetura usada nos
  trabalhos clássicos de membership inference (Shokri et al., 2017; Nasr et al., 2018).
* **CIFAR-10:** uma única camada linear sobre as features ScatterNet já normalizadas
  (Tramèr & Boneh, 2021). Ver ``docs/decisoes.md``.

Os dois modelos só têm camadas ``nn.Linear``, todas compatíveis com o *ghost clipping* do Opacus.
"""

from __future__ import annotations

import torch.nn as nn


def make_mlp(n_features: int = 600, n_classes: int = 100) -> nn.Module:
    sizes = [n_features, 1024, 512, 256, 128]
    layers: list[nn.Module] = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(d_in, d_out), nn.Tanh()]
    layers.append(nn.Linear(sizes[-1], n_classes))
    return nn.Sequential(*layers)


def make_linear(n_features: int, n_classes: int) -> nn.Module:
    return nn.Linear(n_features, n_classes)


def make_model(arch: str, n_features: int, n_classes: int) -> nn.Module:
    if arch == "mlp":
        return make_mlp(n_features, n_classes)
    if arch == "linear":
        return make_linear(n_features, n_classes)
    raise ValueError(f"Arquitetura desconhecida: {arch}")
