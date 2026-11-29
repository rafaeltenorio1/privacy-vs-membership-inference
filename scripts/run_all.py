"""Orquestra o experimento a partir de um arquivo de configuração.

Uso (da raiz do repositório):

    uv run scripts/run_all.py --config configs/quick.yaml
    uv run scripts/run_all.py --config configs/full.yaml --datasets purchase100 --eps inf 8

Cada modelo treinado é salvo em disco; rodar o comando de novo pula o que já existe, então dá para
interromper (Ctrl+C) e retomar depois. Para não pesar no computador, rode com prioridade baixa:

    nice -n 19 uv run scripts/run_all.py --config configs/full.yaml

Para ver ou encerrar qualquer processo do experimento que tenha ficado rodando:

    bash scripts/stop_all.sh --list
    bash scripts/stop_all.sh
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.data import prepare_dataset
from src.evaluate import evaluate_eps
from src.plots import make_all
from src.train import eps_tag, parse_eps, train_one


def summarize(root: Path, cfg: dict) -> None:
    """Junta os attacks.csv de todos os (dataset, ε) em tabelas agregadas.

    * ``tables/attacks_per_target.csv``: uma linha por (dataset, ε, ataque, modelo-alvo);
    * ``tables/summary.csv``: média e desvio padrão entre os modelos-alvo.
    """
    frames = []
    for csv in sorted((root / "raw").glob("*/eps_*/attacks.csv")):
        df = pd.read_csv(csv)
        df.insert(0, "dataset", csv.parent.parent.name)
        df.insert(1, "epsilon", csv.parent.name.removeprefix("eps_"))
        frames.append(df)
    if not frames:
        return
    per_target = pd.concat(frames, ignore_index=True)
    per_target["gap"] = per_target["train_acc"] - per_target["test_acc"]
    metrics = ["train_acc", "test_acc", "gap", "epsilon_spent", "auc", "balanced_acc",
               "tpr_at_1fpr", "tpr_at_01fpr", "eps_empirical"]
    summary = per_target.groupby(["dataset", "epsilon", "attack"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.reset_index()
    summary.insert(3, "n_targets", per_target.groupby(["dataset", "epsilon", "attack"], sort=False).size().values)

    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    per_target.to_csv(tables / "attacks_per_target.csv", index=False)
    summary.to_csv(tables / "summary.csv", index=False, float_format="%.5g")
    print(f"\nTabelas salvas em {tables}/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--datasets", nargs="*", help="roda só estes datasets (padrão: todos do config)")
    parser.add_argument("--eps", nargs="*", help="roda só estes valores de ε (padrão: todos do config)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(cfg["threads"])
    root = Path(cfg["output_dir"])

    datasets = args.datasets or list(cfg["datasets"])
    epsilons = [parse_eps(e) for e in (args.eps or cfg["epsilons"])]

    for name in datasets:
        ds_cfg = cfg["datasets"][name]
        data = prepare_dataset(name, ds_cfg, cfg["n_models"], cfg["split_seed"], root / "raw" / name)
        print(f"\n=== {name}: pool={len(data['y_pool'])}, teste={len(data['y_test'])}, K={cfg['n_models']}")

        for eps in epsilons:
            tag = eps_tag(eps)
            raw_dir = root / "raw" / name / f"eps_{tag}"
            any_trained = False
            for k in range(cfg["n_models"]):
                info = train_one(
                    data, k, eps, ds_cfg, cfg["delta"], cfg["split_seed"],
                    raw_dir=raw_dir,
                    ckpt_dir=Path(cfg["checkpoint_dir"]) / name / f"eps_{tag}",
                )
                spent = info["epsilon_spent"]
                print(
                    f"[{name} ε={tag:>4} modelo {k:2d}] treino={info['train_acc']:.3f} "
                    f"teste={info['test_acc']:.3f} "
                    f"ε gasto={'-' if spent is None else f'{spent:.2f}'} "
                    f"tempo={info['train_time_s']:.0f}s{'' if info['trained_now'] else ' (já existia)'}",
                    flush=True,
                )
                any_trained |= info["trained_now"]

            if any_trained:  # algum modelo mudou: a avaliação antiga dos ataques não vale mais
                for old in ["attacks.csv", "roc.npz"]:
                    (raw_dir / old).unlink(missing_ok=True)
            df = evaluate_eps(raw_dir, data, cfg["n_models"], cfg["delta"])
            mean = df.groupby("attack", sort=False)[["auc", "tpr_at_01fpr", "eps_empirical"]].mean()
            print(f"--- ataques contra {name} ε={tag} (média entre alvos)")
            print(mean.round(4).to_string())

    summarize(root, cfg)
    if (root / "tables" / "summary.csv").exists():
        make_all(root)


if __name__ == "__main__":
    main()
