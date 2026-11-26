"""Calibração leve dos hiperparâmetros do DP-SGD (learning rate e norma de clipping C).

Treina **só o modelo 0** em um único ε intermediário (``tuning.eps`` do config) para cada combinação da
grade e escolhe a de maior acurácia nos **não membros do modelo 0**, que funcionam como conjunto de
validação (mesma distribuição, fora do treino). O conjunto de teste e os ataques **não** são usados.
Os valores escolhidos são copiados à mão para o config e mantidos para todos os outros ε.

    nice -n 19 uv run scripts/tune_dp.py --config configs/full.yaml --dataset purchase100

Resultado: ``results/tables/tuning_<dataset>.csv``.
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
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(cfg["threads"])
    ds_cfg = cfg["datasets"][args.dataset]
    eps = parse_eps(cfg["tuning"]["eps"])
    grid = cfg["tuning"]["grids"][args.dataset]

    root = Path(cfg["output_dir"]) / "tuning"
    data = prepare_dataset(args.dataset, ds_cfg, cfg["n_models"], cfg["split_seed"], root / "raw" / args.dataset)

    rows = []
    for lr, clip in itertools.product(grid["lr"], grid["max_grad_norm"]):
        trial_cfg = {**ds_cfg, "dp": {**ds_cfg["dp"], "lr": lr, "max_grad_norm": clip}}
        name = f"eps_{eps_tag(eps)}_lr{lr:g}_C{clip:g}"
        info = train_one(
            data, 0, eps, trial_cfg, cfg["delta"], cfg["split_seed"],
            raw_dir=root / "raw" / args.dataset / name,
            ckpt_dir=Path(cfg["checkpoint_dir"]) / "tuning" / args.dataset / name,
        )
        rows.append({"lr": lr, "max_grad_norm": clip, "val_acc": info["nonmember_acc"],
                     "train_acc": info["train_acc"], "time_s": info["train_time_s"]})
        print(f"lr={lr:<5g} C={clip:<4g} val={info['nonmember_acc']:.3f} treino={info['train_acc']:.3f} "
              f"({info['train_time_s']:.0f}s)", flush=True)

    df = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
    out = Path(cfg["output_dir"]) / "tables" / f"tuning_{args.dataset}.csv"
    df.to_csv(out, index=False)
    print(f"\nMelhor: {df.iloc[0].to_dict()}\nTabela em {out}")


if __name__ == "__main__":
    main()
