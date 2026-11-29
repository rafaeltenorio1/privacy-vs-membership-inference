"""Calibração leve de hiperparâmetros, com DP (lr e clipping C) ou sem DP (linha de base).

Treina **só o modelo 0** para cada combinação da grade e escolhe a de maior acurácia nos **não membros do
modelo 0**, que funcionam como conjunto de validação (mesma distribuição, fora do treino). O conjunto de
teste e os ataques **não** são usados. Os valores escolhidos são copiados à mão para o config.

* Com DP: grade ``tuning.grids`` em um único ε intermediário (``tuning.eps``); os valores escolhidos
  valem para todos os outros ε.
* Sem DP (``--nondp``): grade ``tuning.nondp_grids``, como um praticante ajustaria o modelo comum.
* Outro ε (``--eps 1 --grid small_eps_grids``): teste de sensibilidade, para saber se os hiperparâmetros
  escolhidos em ``tuning.eps`` são a causa de uma acurácia ruim em ε pequeno (ver ``docs/decisoes.md``).

``--jobs 2`` treina duas combinações ao mesmo tempo (cada uma com metade das threads do config).

    nice -n 19 uv run scripts/tune_dp.py --config configs/full.yaml --dataset purchase100
    nice -n 19 uv run scripts/tune_dp.py --config configs/full.yaml --dataset cifar10 --nondp
    nice -n 19 uv run scripts/tune_dp.py --config configs/full.yaml --dataset purchase100 \
        --eps 1 --grid small_eps_grids --jobs 2

Resultado: ``results/tables/tuning_<dataset>.csv`` (ou ``tuning_nondp_<dataset>.csv``, ou
``tuning_<dataset>_eps<ε>_<grade>.csv`` quando ``--eps``/``--grid`` são dados).
"""

from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.data import prepare_dataset
from src.train import eps_tag, hyperparams, parse_eps, train_one


def _run_trial(job: dict) -> dict:
    """Treina o modelo 0 com uma combinação da grade (roda num processo separado se --jobs > 1)."""
    torch.set_num_threads(job["threads"])
    info = train_one(job["data"], 0, job["eps"], job["trial_cfg"], job["delta"], job["seed"],
                     raw_dir=job["raw_dir"], ckpt_dir=job["ckpt_dir"])
    trial = job["trial"]
    print(" ".join(f"{k}={v:<6g}" for k, v in trial.items()),
          f"val={info['nonmember_acc']:.3f} treino={info['train_acc']:.3f} ({info['train_time_s']:.0f}s)",
          flush=True)
    return {**trial, "val_acc": info["nonmember_acc"], "train_acc": info["train_acc"],
            "epsilon_spent": info["epsilon_spent"], "time_s": info["train_time_s"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--nondp", action="store_true", help="calibra a linha de base sem DP")
    parser.add_argument("--eps", help="ε da calibração (padrão: tuning.eps do config)")
    parser.add_argument("--grid", help="chave da grade em tuning (padrão: grids ou nondp_grids)")
    parser.add_argument("--jobs", type=int, default=1, help="combinações treinadas em paralelo")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(cfg["threads"])
    ds_cfg = cfg["datasets"][args.dataset]
    eps = float("inf") if args.nondp else parse_eps(args.eps or cfg["tuning"]["eps"])
    hp_key = "nondp" if args.nondp else "dp"
    grid = cfg["tuning"][args.grid or ("nondp_grids" if args.nondp else "grids")][args.dataset]

    root = Path(cfg["output_dir"]) / "tuning"
    data = prepare_dataset(args.dataset, ds_cfg, cfg["n_models"], cfg["split_seed"], root / "raw" / args.dataset)

    keys = list(grid)
    jobs = []
    for values in itertools.product(*grid.values()):
        trial = dict(zip(keys, values))
        name = f"eps_{eps_tag(eps)}_" + "_".join(f"{k}{v:g}" for k, v in trial.items())
        jobs.append({
            "trial": trial, "data": data, "eps": eps, "delta": cfg["delta"], "seed": cfg["split_seed"],
            # A grade sobrescreve os hiperparâmetros do ε (inclusive os de dp_per_eps).
            "trial_cfg": {**ds_cfg, "dp_per_eps": {}, hp_key: {**hyperparams(ds_cfg, eps), **trial}},
            "threads": max(1, cfg["threads"] // args.jobs),
            "raw_dir": root / "raw" / args.dataset / name,
            "ckpt_dir": Path(cfg["checkpoint_dir"]) / "tuning" / args.dataset / name,
        })
    if args.jobs == 1:
        rows = [_run_trial(job) for job in jobs]
    else:
        # "spawn": cada processo começa limpo (fork + threads do PyTorch pode travar).
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(_run_trial, jobs))

    df = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
    prefix = "tuning_nondp_" if args.nondp else "tuning_"
    suffix = (f"_eps{args.eps}" if args.eps else "") + (f"_{args.grid}" if args.grid else "")
    out = Path(cfg["output_dir"]) / "tables" / f"{prefix}{args.dataset}{suffix}.csv"
    df.to_csv(out, index=False)
    print(f"\nMelhor: {df.iloc[0].to_dict()}\nTabela em {out}")


if __name__ == "__main__":
    main()
