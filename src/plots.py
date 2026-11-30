"""Figuras e tabela-resumo do artigo, geradas só a partir de ``<output_dir>/tables`` e ``raw/*/roc.npz``.

Figuras (PDF vetorial para o LaTeX + PNG), com textos em inglês:

1. ``privacy_utility_<dataset>``: acurácia de treino e de teste × ε.
2. ``attacks_vs_eps_<dataset>``: AUC e TPR @ 0,1% FPR de cada ataque × ε.
3. ``lira_roc_<dataset>``: curva ROC log-log do LiRA online para ε = ∞, 8 e 1.
4. ``eps_empirical_vs_theoretical``: ε empírico (melhor ataque) × ε teórico.
5. ``summary_<dataset>.csv`` / ``.tex`` / ``.md``: tabela-resumo por dataset (a ``.md`` vai no README).

Escolhas visuais: cada ataque tem sempre a mesma cor **e** o mesmo marcador (a cor nunca é o único
canal); um eixo y por painel; ε = ∞ (sem DP) aparece numa posição à direita, separada do eixo log.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paleta categórica (ordem fixa, validada para daltonismo) e um marcador por ataque.
ATTACK_STYLE = {
    "loss":         ("Loss threshold (Yeom)",          "#257de0", "o"),
    "confidence":   ("Confidence (Song & Mittal)",     "#f47230", "s"),
    "mentr":        ("Modified entropy (Song & Mittal)", "#00b894", "^"),
    "shokri":       ("Shadow models (Shokri)",         "#f2a600", "D"),
    "lira_offline": ("LiRA offline",                   "#ee7fac", "v"),
    "lira_online":  ("LiRA online",                    "#008a17", "P"),
}
DATASET_NAME = {"purchase100": "Purchase-100", "cifar10": "CIFAR-10"}
SHORT_NAME = {"loss": "loss", "confidence": "confidence", "mentr": "modified entropy", "shokri": "Shokri",
              "lira_offline": "LiRA offline", "lira_online": "LiRA online"}
# Rampa sequencial (uma cor, escura → clara) para valores ordenados de ε.
BLUE_RAMP = ["#0e3d7e", "#2370cd", "#6aabf1", "#b6d5f8"]
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
INF_X = 200.0  # posição de ε = ∞ no eixo log

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "lines.markersize": 5, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def _eps_x(eps_col: pd.Series) -> np.ndarray:
    return np.array([INF_X if e == "inf" else float(e) for e in eps_col])


def _format_eps_axis(ax, eps_values) -> None:
    ax.set_xscale("log")
    finite = sorted(float(e) for e in eps_values if e != "inf")
    ticks = finite + ([INF_X] if "inf" in list(eps_values) else [])
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in finite] + (["∞\n(no DP)"] if INF_X in ticks else []))
    # 8 e 10 ficam muito próximos no eixo log: afasta os dois rótulos para não se sobreporem.
    for t, label in zip(ticks, ax.get_xticklabels()):
        if t == 8 and 10 in finite:
            label.set_horizontalalignment("right")
        elif t == 10 and 8 in finite:
            label.set_horizontalalignment("left")
    ax.minorticks_off()
    ax.set_xlabel("privacy budget ε (log scale)")


def _plot_series(ax, x, y, yerr, label, color, marker) -> None:
    """Linha ligando os ε finitos; ε = ∞ aparece como ponto isolado (não há continuidade até ele)."""
    x, y, yerr = np.asarray(x), np.asarray(y), np.asarray(yerr)
    fin = x < INF_X
    ax.errorbar(x[fin], y[fin], yerr=yerr[fin], label=label, color=color, marker=marker, capsize=2)
    if (~fin).any():
        ax.errorbar(x[~fin], y[~fin], yerr=yerr[~fin], color=color, marker=marker, capsize=2, linestyle="none")


def _save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)


def _sorted_eps(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(_x=_eps_x(df["epsilon"])).sort_values("_x")


# ---------------------------------------------------------------------------------------------------
def plot_privacy_utility(summary: pd.DataFrame, dataset: str, out_dir: Path) -> None:
    d = _sorted_eps(summary[(summary.dataset == dataset) & (summary.attack == "loss")])
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for col, label, color, marker in [("train_acc", "train (members)", "#257de0", "o"),
                                      ("test_acc", "test", "#f47230", "s")]:
        _plot_series(ax, d["_x"], d[f"{col}_mean"], d[f"{col}_std"], label, color, marker)
    _format_eps_axis(ax, d["epsilon"])
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{DATASET_NAME.get(dataset, dataset)}: privacy–utility trade-off")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, out_dir / f"privacy_utility_{dataset}")


def plot_attacks_vs_eps(summary: pd.DataFrame, dataset: str, out_dir: Path) -> None:
    d = summary[summary.dataset == dataset]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained")
    panels = [("auc", "attack AUC", 0.5, "random guess"),
              ("tpr_at_01fpr", "TPR at 0.1% FPR", 0.001, "random guess (TPR = FPR)")]
    for ax, (metric, ylabel, chance, chance_label) in zip(axes, panels):
        for attack, (label, color, marker) in ATTACK_STYLE.items():
            a = _sorted_eps(d[d.attack == attack])
            if a.empty:
                continue
            _plot_series(ax, a["_x"], a[f"{metric}_mean"], a[f"{metric}_std"], label, color, marker)
        ax.axhline(chance, color=INK_2, linestyle=":", linewidth=1, label=chance_label)
        _format_eps_axis(ax, d["epsilon"].unique())
        ax.set_ylabel(ylabel)
        if metric == "tpr_at_01fpr":
            ax.set_yscale("log")
    axes[0].set_title(f"{DATASET_NAME.get(dataset, dataset)}: attack success vs. ε")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    _save(fig, out_dir / f"attacks_vs_eps_{dataset}")


def plot_lira_roc(raw_root: Path, dataset: str, out_dir: Path, eps_list=("inf", "8", "1")) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for color, eps in zip(BLUE_RAMP, eps_list):
        f = raw_root / dataset / f"eps_{eps}" / "roc.npz"
        if not f.exists():
            continue
        roc = np.load(f)
        label = "ε = ∞ (no DP)" if eps == "inf" else f"ε = {eps}"
        ax.plot(roc["fpr"], roc["lira_online"].mean(axis=0), color=color, label=label)
    grid = np.logspace(-5, 0, 50)
    ax.plot(grid, grid, color=INK_2, linestyle=":", linewidth=1, label="random guess")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(1e-4, 1), ax.set_ylim(1e-4, 1)
    ax.set_xlabel("false positive rate"), ax.set_ylabel("true positive rate")
    ax.set_title(f"{DATASET_NAME.get(dataset, dataset)}: LiRA (online) ROC")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, out_dir / f"lira_roc_{dataset}")


def plot_eps_empirical(summary: pd.DataFrame, out_dir: Path, floor: float = 1e-3) -> None:
    """ε empírico (melhor ataque em cada ε) × ε teórico, em escala log-log.

    Em escala linear, ε empíricos próximos de 0 ficariam todos colados no eixo. Valores abaixo de ``floor``
    (inclusive 0 = "nenhuma evidência de vazamento") são desenhados no piso, com marcador vazado.
    """
    d = summary[summary.epsilon != "inf"].copy()
    d["eps_theory"] = d["epsilon"].astype(float)
    fig, ax = plt.subplots(figsize=(3.4, 3.5), layout="constrained")
    for (dataset, color, marker) in [("purchase100", "#257de0", "o"), ("cifar10", "#f47230", "s")]:
        dd = d[d.dataset == dataset]
        if dd.empty:
            continue
        best = dd.loc[dd.groupby("epsilon")["eps_empirical_mean"].idxmax()].sort_values("eps_theory")
        x, m, sd = best["eps_theory"].to_numpy(), best["eps_empirical_mean"].to_numpy(), best["eps_empirical_std"].to_numpy()
        y = np.maximum(m, floor)
        lower = np.clip(y - np.maximum(m - sd, floor), 0, None)  # barra de erro sem cruzar o piso
        upper = np.maximum(m + sd, floor) - y
        ax.errorbar(x, y, yerr=[lower, upper], color=color, marker=marker, capsize=2,
                    label=f"{DATASET_NAME[dataset]} (best attack)")
        below = m < floor
        if below.any():
            ax.plot(x[below], y[below], linestyle="none", marker=marker, color=color, markerfacecolor="white")
    lim = [0.3, max(60.0, d["eps_theory"].max() * 1.2)]
    ax.plot(lim, lim, color=INK_2, linestyle=":", linewidth=1, label="empirical = theoretical (DP bound)")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(*lim), ax.set_ylim(floor * 0.7, lim[1])
    ax.set_xlabel("theoretical ε (DP-SGD accountant)")
    ax.set_ylabel("empirical ε (95% lower bound)")
    ax.set_title("Theoretical vs. empirical privacy")
    fig.legend(loc="outside lower center", ncol=1, frameon=False)
    _save(fig, out_dir / "eps_empirical_vs_theoretical")


def summary_table(summary: pd.DataFrame, dataset: str, out_dir: Path) -> pd.DataFrame:
    """Uma linha por ε: acurácias, lacuna e, para cada ataque, AUC e TPR a 1% e 0,1% de FPR."""
    d = _sorted_eps(summary[summary.dataset == dataset])
    base = d[d.attack == "loss"][["epsilon", "epsilon_spent_mean", "train_acc_mean", "test_acc_mean", "gap_mean"]]
    table = base.rename(columns=lambda c: c.removesuffix("_mean")).reset_index(drop=True)
    for attack in ATTACK_STYLE:
        a = d[d.attack == attack].reset_index(drop=True)
        for m in ["auc", "tpr_at_1fpr", "tpr_at_01fpr"]:
            table[f"{attack}_{m}"] = a[f"{m}_mean"]
    table.to_csv(out_dir / f"summary_{dataset}.csv", index=False, float_format="%.4f")

    # Versão LaTeX compacta: AUC / TPR@0,1% dos ataques principais.
    main = ["loss", "mentr", "lira_offline", "lira_online"]
    lines = [
        r"\begin{tabular}{l" + "r" * (4 + len(main)) + "}",
        r"\hline",
        r"$\varepsilon$ & train acc. & test acc. & gap & spent $\varepsilon$ & "
        + " & ".join(ATTACK_STYLE[a][0].replace("&", r"\&") for a in main) + r" \\",
        r"\hline",
    ]
    for _, r in table.iterrows():
        eps = r"$\infty$" if r["epsilon"] == "inf" else r["epsilon"]
        spent = "--" if pd.isna(r["epsilon_spent"]) else f"{r['epsilon_spent']:.2f}"
        cells = [f"{r[f'{a}_auc']:.3f} / {100 * r[f'{a}_tpr_at_01fpr']:.2f}\\%" for a in main]
        lines.append(f"{eps} & {r['train_acc']:.3f} & {r['test_acc']:.3f} & {r['gap']:.3f} & {spent} & "
                     + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (out_dir / f"summary_{dataset}.tex").write_text("\n".join(lines) + "\n")
    return table


def summary_markdown(summary: pd.DataFrame, dataset: str, out_dir: Path) -> str:
    """Tabela-resumo em Markdown (média ± desvio entre os 16 alvos), usada no README."""
    d = _sorted_eps(summary[summary.dataset == dataset]).iloc[::-1]  # ε = ∞ primeiro
    pm = lambda r, m, f=".3f": f"{r[m + '_mean']:{f}} ± {r[m + '_std']:{f}}"
    lines = ["| ε | train acc. | test acc. | gap | LiRA online AUC | LiRA offline AUC "
             "| LiRA TPR @ 0.1% FPR | empirical ε (best attack) |",
             "|---|---|---|---|---|---|---|---|"]
    for eps in d["epsilon"].unique():
        rows = d[d.epsilon == eps].set_index("attack")
        on, off, base = rows.loc["lira_online"], rows.loc["lira_offline"], rows.loc["loss"]
        best_tpr = max(on["tpr_at_01fpr_mean"], off["tpr_at_01fpr_mean"])
        best = rows["eps_empirical_mean"].idxmax()
        label = "∞ (no DP)" if eps == "inf" else eps
        lines.append(
            f"| {label} | {base['train_acc_mean']:.3f} | {pm(base, 'test_acc')} | {base['gap_mean']:.3f} "
            f"| {pm(on, 'auc')} | {pm(off, 'auc')} | {100 * best_tpr:.2f}% "
            f"| {rows.loc[best, 'eps_empirical_mean']:.2f} ({SHORT_NAME[best]}) |"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / f"summary_{dataset}.md").write_text(text)
    return text


def make_all(root: Path) -> None:
    """Gera todas as figuras e tabelas a partir de ``root/tables/summary.csv``."""
    summary = pd.read_csv(root / "tables" / "summary.csv", dtype={"epsilon": str})
    fig_dir, tab_dir = root / "figures", root / "tables"
    for dataset in summary.dataset.unique():
        plot_privacy_utility(summary, dataset, fig_dir)
        plot_attacks_vs_eps(summary, dataset, fig_dir)
        plot_lira_roc(root / "raw", dataset, fig_dir)
        summary_table(summary, dataset, tab_dir)
        summary_markdown(summary, dataset, tab_dir)
    plot_eps_empirical(summary, fig_dir)
    print(f"Figuras salvas em {fig_dir}/")


# ---------------------------------------------------------------------------------------------------
# Experimento extra: defesas sem garantia formal (scripts/run_defenses.py)
# ---------------------------------------------------------------------------------------------------
DEFENSE_STYLE = {
    "early_stop":   ("Early stopping (no DP)", "#f47230", "s"),
    "weight_decay": ("Weight decay (no DP)",   "#00b894", "^"),
    "dropout":      ("Dropout (no DP)",        "#ee7fac", "D"),
}
FRONTIER_METRICS = [("auc", "best-attack AUC"), ("tpr_at_01fpr", "best-attack TPR at 0.1% FPR"),
                    ("eps_empirical", "empirical ε (best attack)")]


def _family(tag: str) -> str:
    return next(f for f in DEFENSE_STYLE if tag.startswith(f))


def _setting(tag: str) -> str:
    """'weight_decay_weight_decay0.03' → 'weight_decay = 0.03'."""
    key, value = re.match(r"(.+?)([\d.e-]+)$", tag.removeprefix(_family(tag) + "_")).groups()
    return f"{key} = {value}"


def best_attack(summary: pd.DataFrame, key: str) -> pd.DataFrame:
    """Uma linha por configuração: acurácia e, para cada métrica, o valor do **melhor** dos 6 ataques
    (a visão do pior caso para o defensor)."""
    rows = []
    for (dataset, value), g in summary.groupby(["dataset", key], sort=False):
        row = {"dataset": dataset, key: value, "test_acc": g["test_acc_mean"].iloc[0],
               "test_acc_std": g["test_acc_std"].iloc[0], "gap": g["gap_mean"].iloc[0]}
        for m, _ in FRONTIER_METRICS:
            i = g[f"{m}_mean"].idxmax()
            row.update({m: g.loc[i, f"{m}_mean"], f"{m}_std": g.loc[i, f"{m}_std"], f"{m}_attack": g.loc[i, "attack"]})
        rows.append(row)
    return pd.DataFrame(rows)


def plot_defense_frontier(dp_summary: pd.DataFrame, def_summary: pd.DataFrame, dataset: str, out_dir: Path) -> None:
    """Sucesso do melhor ataque × acurácia de teste: DP (curva por ε) contra defesas sem DP.

    Quanto mais para a direita (mais útil) e mais para baixo (menos vazamento), melhor a defesa.
    """
    dp = best_attack(dp_summary[dp_summary.dataset == dataset], "epsilon")
    dfn = best_attack(def_summary[def_summary.dataset == dataset], "defense")
    base, dp = dp[dp.epsilon == "inf"], _sorted_eps(dp[dp.epsilon != "inf"])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), layout="constrained")
    for ax, (m, ylabel) in zip(axes, FRONTIER_METRICS):
        ax.errorbar(dp["test_acc"], dp[m], yerr=dp[f"{m}_std"], color="#257de0", marker="o", capsize=2,
                    label="DP-SGD (label = ε)")
        ax.errorbar(base["test_acc"], base[m], yerr=base[f"{m}_std"], color=INK, marker="*", markersize=9,
                    linestyle="none", capsize=2, label="no defense (no DP)")
        for family, (label, color, marker) in DEFENSE_STYLE.items():
            f = dfn[dfn.defense.map(_family) == family]
            if not f.empty:
                ax.errorbar(f["test_acc"], f[m], yerr=f[f"{m}_std"], color=color, marker=marker,
                            linestyle="none", capsize=2, label=label)
        if m == "auc":
            for _, r in dp.iterrows():
                ax.annotate(r["epsilon"], (r["test_acc"], r[m]), textcoords="offset points", xytext=(3, 3),
                            fontsize=6.5, color=INK_2)
        if m == "tpr_at_01fpr":
            ax.set_yscale("log")
            ax.axhline(0.001, color=INK_2, linestyle=":", linewidth=1)
        if m == "auc":
            ax.axhline(0.5, color=INK_2, linestyle=":", linewidth=1)
        ax.set_xlabel("test accuracy")
        ax.set_ylabel(ylabel)
    axes[0].set_title(f"{DATASET_NAME.get(dataset, dataset)}: DP vs. defenses without guarantees", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
    _save(fig, out_dir / f"defenses_frontier_{dataset}")


def defenses_table(dp_summary: pd.DataFrame, def_summary: pd.DataFrame, dataset: str, out_dir: Path) -> pd.DataFrame:
    """Cada defesa ao lado do ponto de DP com acurácia de teste mais próxima (CSV + Markdown)."""
    dp = best_attack(dp_summary[(dp_summary.dataset == dataset) & (dp_summary.epsilon != "inf")], "epsilon")
    dfn = best_attack(def_summary[def_summary.dataset == dataset], "defense")
    rows = []
    for _, r in dfn.iterrows():
        twin = dp.loc[(dp["test_acc"] - r["test_acc"]).abs().idxmin()]
        rows.append({
            "defense": DEFENSE_STYLE[_family(r["defense"])][0].removesuffix(" (no DP)"), "setting": _setting(r["defense"]),
            "test_acc": r["test_acc"], "gap": r["gap"], "auc": r["auc"], "tpr_at_01fpr": r["tpr_at_01fpr"],
            "eps_empirical": r["eps_empirical"],
            "dp_epsilon": twin["epsilon"], "dp_test_acc": twin["test_acc"], "dp_gap": twin["gap"], "dp_auc": twin["auc"],
            "dp_tpr_at_01fpr": twin["tpr_at_01fpr"], "dp_eps_empirical": twin["eps_empirical"],
        })
    table = pd.DataFrame(rows).sort_values("test_acc", ascending=False)
    table.to_csv(out_dir / f"defenses_{dataset}.csv", index=False, float_format="%.4f")
    lines = ["| defense (no DP) | setting | test acc. | gap | best AUC | TPR @ 0.1% FPR | emp. ε "
             "| DP ε at similar acc. | DP test acc. | DP gap | DP best AUC | DP TPR @ 0.1% FPR | DP emp. ε |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['defense']} | {r['setting']} | {r['test_acc']:.3f} | {r['gap']:.3f} | {r['auc']:.3f} "
                     f"| {100 * r['tpr_at_01fpr']:.2f}% | {r['eps_empirical']:.2f} | {r['dp_epsilon']} "
                     f"| {r['dp_test_acc']:.3f} | {r['dp_gap']:.3f} | {r['dp_auc']:.3f} "
                     f"| {100 * r['dp_tpr_at_01fpr']:.2f}% | {r['dp_eps_empirical']:.2f} |")
    (out_dir / f"defenses_{dataset}.md").write_text("\n".join(lines) + "\n")
    return table
