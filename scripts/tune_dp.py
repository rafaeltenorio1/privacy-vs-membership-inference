"""Calibração leve de hiperparâmetros, com DP (lr e clipping C) ou sem DP (linha de base).

Treina **só o modelo 0** para cada combinação da grade e escolhe a de maior acurácia nos **não membros do
modelo 0**, que funcionam como conjunto de validação (mesma distribuição, fora do treino). O conjunto de
teste e os ataques **não** são usados. Os valores escolhidos são copiados à mão para o config.

* Com DP: grade ``tuning.grids`` em um único ε intermediário (``tuning.eps``); os valores escolhidos
  valem para todos os outros ε.
* Sem DP (``--nondp``): grade ``tuning.nondp_grids``, como um praticante ajustaria o modelo comum.

    nice -n 19 uv run scripts/tune_dp.py --config configs/full.yaml --dataset purchase100
    nice -n 19 uv run scripts/tune_dp.py --config configs/full.yaml --dataset cifar10 --nondp

Resultado: ``results/tables/tuning_<dataset>.csv`` (ou ``tuning_nondp_<dataset>.csv``).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.data import prepare_dataset
from src.train import eps_tag, parse_eps, train_one


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--nondp", action="store_true", help="calibra a linha de base sem DP")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(cfg["threads"])
    ds_cfg = cfg["datasets"][args.dataset]
    eps = float("inf") if args.nondp else parse_eps(cfg["tuning"]["eps"])
    hp_key = "nondp" if args.nondp else "dp"
    grid = cfg["tuning"]["nondp_grids" if args.nondp else "grids"][args.dataset]

    root = Path(cfg["output_dir"]) / "tuning"
    data = prepare_dataset(args.dataset, ds_cfg, cfg["n_models"], cfg["split_seed"], root / "raw" / args.dataset)

    rows = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        trial = dict(zip(keys, values))
        trial_cfg = {**ds_cfg, hp_key: {**ds_cfg[hp_key], **trial}}
        name = f"eps_{eps_tag(eps)}_" + "_".join(f"{k}{v:g}" for k, v in trial.items())
        info = train_one(
            data, 0, eps, trial_cfg, cfg["delta"], cfg["split_seed"],
            raw_dir=root / "raw" / args.dataset / name,
            ckpt_dir=Path(cfg["checkpoint_dir"]) / "tuning" / args.dataset / name,
        )
        rows.append({**trial, "val_acc": info["nonmember_acc"],
                     "train_acc": info["train_acc"], "time_s": info["train_time_s"]})
        print(" ".join(f"{k}={v:<6g}" for k, v in trial.items()),
              f"val={info['nonmember_acc']:.3f} treino={info['train_acc']:.3f} ({info['train_time_s']:.0f}s)",
              flush=True)

    df = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
    prefix = "tuning_nondp_" if args.nondp else "tuning_"
    out = Path(cfg["output_dir"]) / "tables" / f"{prefix}{args.dataset}.csv"
    df.to_csv(out, index=False)
    print(f"\nMelhor: {df.iloc[0].to_dict()}\nTabela em {out}")


if __name__ == "__main__":
    main()
