"""Experimento extra: defesas **sem garantia formal** contra membership inference.

Pergunta: com a mesma acurácia, a privacidade diferencial protege mais do que simplesmente regularizar um
modelo comum? Comparamos o DP-SGD com três defesas "baratas", todas sem DP:

* **early stopping**: treinar menos épocas;
* **weight decay** forte (penalidade L2 nos pesos);
* **dropout** (só no Purchase-100; no CIFAR-10 o modelo é uma única camada linear).

As intensidades vêm de ``cheap_defenses`` no config. Elas foram escolhidas **só pela acurácia** (triagem
com ``scripts/tune_dp.py --nondp --grid screen_*``), como as mais próximas da acurácia da DP em ε = 8 e
ε = 1; ver ``docs/decisoes.md``. Cada defesa recebe os mesmos 16 modelos (mesmas metades do pool) e os
mesmos 6 ataques do experimento principal.

Uso (depois de ``scripts/run_all.py``, que gera os resultados de DP usados na comparação):

    nice -n 19 uv run scripts/run_defenses.py --config configs/full.yaml
    nice -n 19 uv run scripts/run_defenses.py --config configs/full.yaml --only purchase100:dropout   # em partes

Saídas: ``results/raw/<dataset>/def_<defesa>/``, ``results/tables/defenses_*`` e
``results/figures/defenses_frontier_<dataset>.{pdf,png}``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.data import prepare_dataset
from src.evaluate import collect_results, evaluate_eps
from src.plots import defenses_table, plot_defense_frontier
from src.train import train_one


def variant_name(family: str, overrides: dict) -> str:
    """Nome da pasta de uma defesa, ex.: early_stop_epochs2, weight_decay_weight_decay0.03."""
    return family + "_" + "_".join(f"{k}{v:g}" for k, v in overrides.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--only", nargs="*", metavar="DATASET:DEFESA",
                        help="roda só estes pares, ex.: purchase100:dropout cifar10:early_stop (padrão: todos)")
    args = parser.parse_args()
    wanted = {tuple(item.split(":")) for item in args.only} if args.only else None

    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(cfg["threads"])
    root = Path(cfg["output_dir"])

    for name in cfg["cheap_defenses"]:
        if wanted is not None and not any(ds == name for ds, _ in wanted):
            continue
        ds_cfg = cfg["datasets"][name]
        data = prepare_dataset(name, ds_cfg, cfg["n_models"], cfg["split_seed"], root / "raw" / name)
        for family, variants in cfg["cheap_defenses"][name].items():
            if wanted is not None and (name, family) not in wanted:
                continue
            for overrides in variants:
                tag = variant_name(family, overrides)
                # Mesmo treino da linha de base sem DP, trocando só o que a defesa muda.
                def_cfg = {**ds_cfg, "nondp": {**ds_cfg["nondp"], **overrides}}
                raw_dir = root / "raw" / name / f"def_{tag}"
                any_trained = False
                for k in range(cfg["n_models"]):
                    info = train_one(data, k, float("inf"), def_cfg, cfg["delta"], cfg["split_seed"],
                                     raw_dir=raw_dir, ckpt_dir=Path(cfg["checkpoint_dir"]) / name / f"def_{tag}")
                    any_trained |= info["trained_now"]
                    print(f"[{name} {tag} modelo {k:2d}] treino={info['train_acc']:.3f} "
                          f"teste={info['test_acc']:.3f}{'' if info['trained_now'] else ' (já existia)'}", flush=True)
                if any_trained:
                    for old in ["attacks.csv", "roc.npz"]:
                        (raw_dir / old).unlink(missing_ok=True)
                df = evaluate_eps(raw_dir, data, cfg["n_models"], cfg["delta"])
                print(f"--- ataques contra {name} {tag} (média entre alvos)")
                print(df.groupby("attack", sort=False)[["auc", "tpr_at_01fpr", "eps_empirical"]].mean().round(4).to_string())

    collected = collect_results(root / "raw", prefix="def_", column="defense")
    if collected is None:
        return
    per_target, summary = collected
    tables, figures = root / "tables", root / "figures"
    per_target.to_csv(tables / "defenses_per_target.csv", index=False)
    summary.to_csv(tables / "defenses_summary.csv", index=False, float_format="%.5g")
    dp_summary = pd.read_csv(tables / "summary.csv", dtype={"epsilon": str})
    for dataset in summary.dataset.unique():
        plot_defense_frontier(dp_summary, summary, dataset, figures)
        defenses_table(dp_summary, summary, dataset, tables)
    print(f"\nTabelas e figuras salvas em {tables}/ e {figures}/")


if __name__ == "__main__":
    main()
