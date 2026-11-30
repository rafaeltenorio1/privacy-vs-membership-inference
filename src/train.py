"""Treino dos modelos-alvo, com ou sem privacidade diferencial (DP-SGD via Opacus).

Para cada (dataset, ε, k) treinamos o modelo k sobre os seus membros (``keep[k]``) e salvamos:

* ``checkpoints/<dataset>/eps_<ε>/model_<k>.pt``: os pesos;
* ``results/raw/<dataset>/eps_<ε>/model_<k>.npz``: os **logits** do modelo para todo o pool e para o
  teste. É tudo de que os ataques precisam: o atacante caixa-preta só vê as saídas do modelo;
* ``results/raw/<dataset>/eps_<ε>/model_<k>.json``: acurácias, ε realmente gasto, tempo e hiperparâmetros.

Se esses arquivos já existem **com os mesmos hiperparâmetros**, o treino é pulado. Assim o pipeline pode
ser interrompido e retomado. Se os hiperparâmetros do config mudaram, o modelo é treinado de novo.

Hiperparâmetros: ``ds_cfg["nondp"]`` sem DP; com DP, ``ds_cfg["dp"]`` com os ajustes do ε em questão
(``ds_cfg["dp_per_eps"]``, por exemplo ``{"1": {"lr": 1.0}}``), ver ``hyperparams``.

DP-SGD em uma frase
-------------------
A cada passo, o gradiente de **cada exemplo** é cortado para ter norma no máximo C (``max_grad_norm``),
os gradientes cortados são somados e recebem ruído gaussiano de desvio σ·C. O Opacus escolhe σ
(``noise_multiplier``) para que o treino inteiro respeite o (ε, δ) pedido (Abadi et al., 2016).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import make_model

# Avisos informativos do Opacus que se repetem a cada modelo e não indicam problema:
# - "Secure RNG turned off": o gerador de ruído não é criptograficamente seguro (ok para pesquisa);
# - "Full backward hook ...": efeito interno do ghost clipping quando a entrada não exige gradiente.
warnings.filterwarnings("ignore", message="Secure RNG turned off")
warnings.filterwarnings("ignore", message="Full backward hook is firing")


def eps_tag(eps: float) -> str:
    """Nome usado em pastas e tabelas: 'inf', '8', '0.5', ..."""
    return "inf" if math.isinf(eps) else f"{eps:g}"


def parse_eps(value) -> float:
    return float("inf") if str(value).lower() in {"inf", "infinity", ".inf"} else float(value)


def hyperparams(ds_cfg: dict, eps: float) -> dict:
    """Hiperparâmetros usados para treinar com privacidade ε.

    Com DP: os valores de ``dp``, sobrescritos pelos de ``dp_per_eps[ε]`` quando existirem (o lr de cada ε
    é calibrado separadamente; ver ``docs/decisoes.md``).
    """
    if math.isinf(eps):
        return dict(ds_cfg["nondp"])
    per_eps = {eps_tag(parse_eps(key)): value for key, value in (ds_cfg.get("dp_per_eps") or {}).items()}
    return {**ds_cfg["dp"], **per_eps.get(eps_tag(eps), {})}


def _make_optimizer(params, hp: dict) -> torch.optim.Optimizer:
    if hp["optimizer"] == "adam":
        return torch.optim.Adam(params, lr=hp["lr"], weight_decay=hp.get("weight_decay", 0.0))
    if hp["optimizer"] == "sgd":
        return torch.optim.SGD(
            params, lr=hp["lr"], momentum=hp.get("momentum", 0.0), weight_decay=hp.get("weight_decay", 0.0)
        )
    raise ValueError(f"Otimizador desconhecido: {hp['optimizer']}")


@torch.no_grad()
def predict_logits(model: nn.Module, X: torch.Tensor, batch_size: int = 4096) -> np.ndarray:
    """Logits do modelo para todas as linhas de X (em lotes, para economizar memória)."""
    model.eval()
    out = [model(X[i : i + batch_size].float()) for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy().astype(np.float32)


def train_one(
    data: dict,
    k: int,
    eps: float,
    ds_cfg: dict,
    delta: float,
    seed: int,
    raw_dir: Path,
    ckpt_dir: Path,
) -> dict:
    """Treina o modelo k com privacidade ε (ε = inf significa treino comum, sem DP).

    Devolve as informações do modelo; ``trained_now`` diz se ele foi treinado agora (False = já existia).
    """
    out_npz = raw_dir / f"model_{k:02d}.npz"
    out_json = raw_dir / f"model_{k:02d}.json"
    use_dp = not math.isinf(eps)
    hp = hyperparams(ds_cfg, eps)
    if out_npz.exists() and out_json.exists():
        saved = json.loads(out_json.read_text())
        if saved["hyperparams"] == hp:
            return {**saved, "trained_now": False}
        print(f"  (modelo {k} de ε={eps_tag(eps)} tinha outros hiperparâmetros: treinando de novo)", flush=True)
    model_seed = seed * 1000 + k  # cada modelo tem a sua seed (inicialização, ordem dos lotes, ruído)
    torch.manual_seed(model_seed)

    X_pool = torch.from_numpy(data["X_pool"])
    y_pool = torch.from_numpy(data["y_pool"])
    members = np.flatnonzero(data["keep"][k])
    train_ds = TensorDataset(X_pool[members], y_pool[members])
    loader = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=True)

    model = make_model(ds_cfg["arch"], data["n_features"], data["n_classes"], dropout=hp.get("dropout", 0.0))
    optimizer = _make_optimizer(model.parameters(), hp)
    criterion = nn.CrossEntropyLoss()

    privacy_engine = None
    if use_dp:
        from opacus import PrivacyEngine

        privacy_engine = PrivacyEngine(accountant=hp.get("accountant", "rdp"))
        model, optimizer, criterion, loader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            criterion=criterion,
            data_loader=loader,  # vira amostragem de Poisson: cada exemplo entra em cada lote com prob. q
            target_epsilon=eps,
            target_delta=delta,
            epochs=hp["epochs"],
            max_grad_norm=hp["max_grad_norm"],
            grad_sample_mode="ghost",  # mesmo resultado, bem mais rápido (ver docs/decisoes.md)
        )

    start = time.time()
    model.train()
    for _ in range(hp["epochs"]):
        for xb, yb in loader:
            if len(xb) == 0:  # com amostragem de Poisson um lote pode sair vazio
                continue
            optimizer.zero_grad()
            loss = criterion(model(xb.float()), yb)
            loss.backward()
            optimizer.step()
    train_time = time.time() - start

    # Com DP, o Opacus embrulha o modelo; os pesos "de verdade" ficam em ._module.
    net = model._module if hasattr(model, "_module") else model
    logits_pool = predict_logits(net, X_pool)
    logits_test = predict_logits(net, torch.from_numpy(data["X_test"]))

    keep_k = data["keep"][k]
    pred_pool = logits_pool.argmax(1)
    info = {
        "model_id": k,
        "seed": model_seed,
        "epsilon_target": eps_tag(eps),
        "epsilon_spent": privacy_engine.get_epsilon(delta) if use_dp else None,
        "delta": delta if use_dp else None,
        "noise_multiplier": optimizer.noise_multiplier if use_dp else None,
        "train_acc": float((pred_pool[keep_k] == data["y_pool"][keep_k]).mean()),
        "nonmember_acc": float((pred_pool[~keep_k] == data["y_pool"][~keep_k]).mean()),
        "test_acc": float((logits_test.argmax(1) == data["y_test"]).mean()),
        "n_members": int(keep_k.sum()),
        "train_time_s": round(train_time, 1),
        "hyperparams": hp,
    }

    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), ckpt_dir / f"model_{k:02d}.pt")
    np.savez(out_npz, logits_pool=logits_pool, logits_test=logits_test)
    out_json.write_text(json.dumps(info, indent=2))  # o .json é gravado por último: marca "concluído"
    return {**info, "trained_now": True}
