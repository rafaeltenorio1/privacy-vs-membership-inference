"""Roda todos os ataques contra cada modelo-alvo e calcula as métricas.

Protocolo (ver ``docs/decisoes.md``), para cada (dataset, ε):

1. Carrega os logits dos K modelos no pool inteiro e calcula os sinais (``src/attacks/signals.py``).
2. Para cada modelo-alvo k:
   * os **shadow models** são todos os outros K-1 modelos (o atacante os treinou, então sabe quem é
     membro de cada um);
   * o conjunto de avaliação tem o mesmo número de membros e não membros de k (base rate de 50%);
   * cada ataque dá uma pontuação a cada exemplo; com ela calculamos AUC, TPR@FPR e a curva ROC;
   * os **limiares** (para a acurácia balanceada e para o ε empírico) são escolhidos atacando um
     shadow model, como se ele fosse o alvo, e depois aplicados ao alvo. Os membros reais do alvo nunca
     são usados para escolher nada.
3. Salva uma linha por (ataque, alvo) em ``<output_dir>/raw/<dataset>/eps_<ε>/attacks.csv`` e as curvas ROC
   em ``roc.npz``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.attacks import entropy, lira, loss, shadow
from src.attacks.signals import compute_all
from src.metrics import ROC_GRID, attack_metrics, balanced_eval_set, best_balanced_threshold, best_eps_threshold

# Nome → função de ataque. Todas têm a assinatura (sig, y, keep, target, shadows) → pontuações.
ATTACKS = {
    "loss": loss.attack,
    "confidence": entropy.confidence_attack,
    "mentr": entropy.mentr_attack,
    "shokri": shadow.attack,
    "lira_offline": lira.offline,
    "lira_online": lira.online,
}


def load_logits(raw_dir: Path, n_models: int) -> tuple[np.ndarray, list[dict]]:
    logits = np.stack([np.load(raw_dir / f"model_{k:02d}.npz")["logits_pool"] for k in range(n_models)])
    infos = [json.loads((raw_dir / f"model_{k:02d}.json").read_text()) for k in range(n_models)]
    return logits, infos


def evaluate_eps(raw_dir: Path, splits: dict, n_models: int, delta: float, targets: list[int] | None = None) -> pd.DataFrame:
    """Avalia todos os ataques contra os alvos de um (dataset, ε). Retoma do CSV se já existir."""
    out_csv, out_roc = raw_dir / "attacks.csv", raw_dir / "roc.npz"
    if out_csv.exists() and out_roc.exists():
        return pd.read_csv(out_csv)

    keep, y = splits["keep"], splits["y_pool"]
    logits, infos = load_logits(raw_dir, n_models)
    sig = compute_all(logits, y)
    del logits

    rows, rocs = [], {name: [] for name in ATTACKS}
    for k in targets if targets is not None else range(n_models):
        others = [j for j in range(n_models) if j != k]
        cal = others[0]  # shadow model usado para escolher os limiares
        cal_shadows = [j for j in others if j != cal]

        eval_idx = balanced_eval_set(keep[k], seed=k)
        cal_idx = balanced_eval_set(keep[cal], seed=1000 + k)
        labels, cal_labels = keep[k][eval_idx].astype(int), keep[cal][cal_idx].astype(int)

        for name, fn in ATTACKS.items():
            scores = fn(sig, y, keep, k, others)[eval_idx]
            cal_scores = fn(sig, y, keep, cal, cal_shadows)[cal_idx]
            m = attack_metrics(
                scores, labels,
                acc_threshold=best_balanced_threshold(cal_scores, cal_labels),
                eps_threshold=best_eps_threshold(cal_scores, cal_labels, delta),
                delta=delta,
            )
            rocs[name].append(m.pop("roc_tpr"))
            rows.append({"attack": name, "target": k, "n_eval": len(eval_idx), **m,
                         "train_acc": infos[k]["train_acc"], "test_acc": infos[k]["test_acc"],
                         "epsilon_spent": infos[k]["epsilon_spent"]})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    np.savez(out_roc, fpr=ROC_GRID, **{name: np.array(v) for name, v in rocs.items()})
    return df


METRICS = ["train_acc", "test_acc", "gap", "epsilon_spent", "auc", "balanced_acc",
           "tpr_at_1fpr", "tpr_at_01fpr", "eps_empirical"]


def collect_results(raw_root: Path, prefix: str, column: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Junta os ``attacks.csv`` de ``raw_root/<dataset>/<prefix><valor>/``.

    Devolve (uma linha por alvo, média e desvio entre alvos). ``column`` é o nome da coluna que recebe
    <valor>: "epsilon" para as pastas ``eps_*`` e "defense" para as pastas ``def_*``.
    """
    frames = []
    for csv in sorted(raw_root.glob(f"*/{prefix}*/attacks.csv")):
        df = pd.read_csv(csv)
        df.insert(0, "dataset", csv.parent.parent.name)
        df.insert(1, column, csv.parent.name.removeprefix(prefix))
        frames.append(df)
    if not frames:
        return None
    per_target = pd.concat(frames, ignore_index=True)
    per_target["gap"] = per_target["train_acc"] - per_target["test_acc"]
    keys = ["dataset", column, "attack"]
    summary = per_target.groupby(keys, sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.reset_index()
    summary.insert(3, "n_targets", per_target.groupby(keys, sort=False).size().values)
    return per_target, summary

