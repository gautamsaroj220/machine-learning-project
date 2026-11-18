"""EDA figures. Each function draws one figure, saves it to reports/figures/ and returns data.

Colors follow a validated palette: classes Low/Medium/High use the first three
categorical slots (blue, orange, aqua; all-pairs CVD-safe), magnitude uses a
single blue ramp, signed values (correlations, z-scores) use a blue<->red
diverging map with a gray midpoint.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import wilcoxon
from sklearn.feature_selection import mutual_info_classif

from . import schema
from .config import FIGURES_DIR, SEED
from .labels import CLASS_NAMES

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e4e3df"
CLASS_COLORS = dict(zip(CLASS_NAMES, ["#2a78d6", "#eb6834", "#1baf7a"]))
ACCENT = "#2a78d6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f0efec", "#9ec5f4", "#3987e5", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b52f2e"])


def setup_style() -> None:
    sns.set_theme(style="ticks", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def savefig(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png")


def _tasks_present(classes) -> list[str]:
    return [t for t in schema.TASK_ORDER if t in set(classes)]


# 1. Inventory ---------------------------------------------------------------
def fig_inventory(overview: pd.DataFrame, bio: pd.DataFrame) -> pd.DataFrame:
    """Subject x recording presence (from the task overview) and windows per task."""
    ov = overview.copy()
    ov = ov.loc[:, sorted(ov.columns, key=lambda c: (_order_key(c), c))]
    ov = ov.loc[ov.sum(axis=1).sort_values(ascending=False).index]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [3, 2]})
    a.imshow(ov.to_numpy(int), aspect="auto", cmap=LinearSegmentedColormap.from_list("p", ["#f0efec", ACCENT]),
             interpolation="nearest")
    a.set_xticks(range(ov.shape[1]), ov.columns, rotation=60, ha="right", fontsize=8)
    a.set_yticks(range(ov.shape[0]), ov.index, fontsize=6)
    a.grid(False)
    a.set_title(f"Recordings per subject ({ov.shape[0]} IDs; blue = recorded)", loc="left")
    w = bio.groupby("Class").size().reindex(_tasks_present(bio.Class))
    b.barh(w.index[::-1], w.values[::-1], color=ACCENT, height=0.6)
    for y, v in enumerate(w.values[::-1]):
        b.text(v, y, f" {v}", va="center", fontsize=9, color=INK_2)
    b.set_title("60 s physio windows per task", loc="left")
    b.grid(axis="x", color=GRID)
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    savefig(fig, "01_inventory")
    return ov


def _order_key(col: str) -> int:
    """'n-back_0' -> n-back, 'cobot-task-3' -> cobot-task, 'rest-1' -> rest (Day-2 rest after Day-1)."""
    base = col.rsplit("_", 1)[0] if "_" in col else col.rsplit("-", 1)[0]
    day2_rest = base == "rest" and "_" not in col
    if day2_rest:
        return schema.TASK_ORDER.index("manual-task") - 0.5
    return schema.TASK_ORDER.index(base) if base in schema.TASK_ORDER else 99


# 2. Label distributions -------------------------------------------------------
def fig_label_distributions(labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels[~labels.ambiguous]
    order = _tasks_present(lab.Class)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, col, title in [(axes[0], "STAI", "STAI-Y1 (state anxiety, 20-80)"),
                           (axes[1], "NASA", "NASA-TLX (workload, 0-100)")]:
        sns.boxplot(lab, x="Class", y=col, order=order, ax=ax, color="#cde2fb", width=0.6,
                    linecolor=ACCENT, fliersize=2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)
    share = (lab.groupby("Class").STAI_class.value_counts(normalize=True).unstack(fill_value=0)
             .reindex(order)[[0, 1, 2]])
    bottom = np.zeros(len(share))
    for k, name in enumerate(CLASS_NAMES):
        axes[2].bar(share.index, share[k], bottom=bottom, color=CLASS_COLORS[name], label=name,
                    width=0.7, edgecolor=SURFACE, linewidth=2)
        bottom += share[k].to_numpy()
    axes[2].set_title("Per-subject stress class share by task", loc="left")
    axes[2].set_ylabel("share of task runs")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.28))
    fig.tight_layout()
    savefig(fig, "02_label_distributions")
    return share


# 3. Manipulation check --------------------------------------------------------
def manipulation_check(labels: pd.DataFrame) -> pd.DataFrame:
    """Paired change from the same subject's same-day rest, with a Wilcoxon signed-rank test."""
    lab = labels[~labels.ambiguous]
    rest = lab[lab.Class == "rest"].set_index(["ID", "Day"])[["STAI", "NASA"]]
    rows, deltas = [], []
    for task in _tasks_present(lab.Class):
        if task == "rest":
            continue
        t = lab[lab.Class == task].groupby(["ID", "Day"])[["STAI", "NASA"]].mean()
        d = (t - rest.reindex(t.index)).dropna()
        for col in ("STAI", "NASA"):
            if len(d) >= 5 and (d[col] != 0).any():
                p = wilcoxon(d[col]).pvalue
            else:
                p = np.nan
            rows.append({"task": task, "score": col, "n": len(d), "median_delta": d[col].median(), "p": p})
        deltas.append(d.assign(task=task).reset_index())
    res = pd.DataFrame(rows)
    res["p_bonferroni"] = (res.p * len(res)).clip(upper=1)
    long = pd.concat(deltas).melt(id_vars=["ID", "Day", "task"], value_vars=["STAI", "NASA"],
                                  var_name="score", value_name="delta")
    order = [t for t in schema.TASK_ORDER if t in set(long.task)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=False)
    for ax, col in zip(axes, ["STAI", "NASA"]):
        d = long[long.score == col]
        ax.axhline(0, color=MUTED, lw=1)
        sns.boxplot(d, x="task", y="delta", order=order, ax=ax, color="#cde2fb", linecolor=ACCENT,
                    width=0.6, fliersize=0)
        sns.stripplot(d, x="task", y="delta", order=order, ax=ax, color=INK_2, size=2.5, alpha=0.5, jitter=0.2)
        r = res[res.score == col].set_index("task")
        top = d.delta.max()
        for i, t in enumerate(order):
            pb = r.loc[t, "p_bonferroni"]
            mark = "***" if pb < 0.001 else "**" if pb < 0.01 else "*" if pb < 0.05 else "ns"
            ax.text(i, top, mark, ha="center", va="bottom", fontsize=9, color=INK_2)
        ax.set_title(f"{col}: change from same-day rest (Bonferroni-corrected Wilcoxon)", loc="left")
        ax.set_xlabel("")
        ax.set_ylabel(f"{col} task − rest")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    savefig(fig, "03_manipulation_check")
    return res


# 4. Raw signals ----------------------------------------------------------------
def fig_raw_signals(sessions: dict[str, pd.DataFrame], channels: list[str], fs: int = 256,
                    seconds: int = 60, title: str = "") -> None:
    """Overlay-free small multiples: one row per channel, one column per session."""
    fig, axes = plt.subplots(len(channels), len(sessions), figsize=(15, 2.0 * len(channels)),
                             sharex=True, sharey="row", squeeze=False)
    for j, (name, df) in enumerate(sessions.items()):
        n = min(len(df), seconds * fs)
        t = np.arange(n) / fs
        for i, ch in enumerate(channels):
            ax = axes[i, j]
            ax.plot(t, df[ch].to_numpy()[:n], color=ACCENT, lw=0.6)
            if j == 0:
                ax.set_ylabel(ch, rotation=0, ha="right", va="center")
            if i == 0:
                ax.set_title(name, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("seconds")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "04_raw_signals")


# 5. EEG quality ----------------------------------------------------------------
def fig_eeg_quality(eeg: pd.DataFrame) -> pd.DataFrame:
    """Robust z of each subject's median log total band power, per channel.

    A dry electrode with poor contact shows up as a subject-channel cell far from
    that channel's typical power (|z| > 3).
    """
    # load_eeg() has already set negative (invalid) powers to NaN; a window with any
    # invalid band gets NaN total power and is ignored by the per-subject median.
    tot = pd.DataFrame({
        ch: np.log10(sum(eeg[f"EEG_{i}_{b}"] for b in schema.EEG_BANDS) + 1e-12)
        for i, ch in enumerate(schema.EEG_CHANNELS)
    })
    tot["ID"] = eeg["ID"].to_numpy()
    med = tot.groupby("ID").median()
    mad = (med - med.median()).abs().median() * 1.4826
    z = (med - med.median()) / mad
    fig, ax = plt.subplots(figsize=(8, 12))
    sns.heatmap(z, cmap=DIV, center=0, vmin=-6, vmax=6, ax=ax,
                cbar_kws={"label": "robust z of median log power", "shrink": 0.5}, linewidths=0.5,
                linecolor=SURFACE)
    ax.set_title("EEG channel quality per subject (|z| > 3 = suspect)", loc="left")
    ax.set_ylabel("subject")
    ax.tick_params(axis="y", labelsize=6)
    savefig(fig, "05_eeg_quality")
    return z


# 6. Physiology per task ----------------------------------------------------------
def fig_physio_by_task(bio: pd.DataFrame) -> pd.DataFrame:
    d = bio[["ID", "Class"]].copy()
    d["Heart rate (bpm)"] = 60000 / bio["HRV_MeanNN"]
    d["EDA level"] = bio["EDA_mean"]
    d["Breathing (RSP_Mean)"] = bio["RSP_Mean"]
    cols = ["Heart rate (bpm)", "EDA level", "Breathing (RSP_Mean)"]
    z = d.groupby("ID")[cols].transform(lambda s: (s - s.mean()) / s.std())
    z[["ID", "Class"]] = d[["ID", "Class"]]
    order = _tasks_present(d.Class)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
    for ax, col in zip(axes, cols):
        ax.axhline(0, color=MUTED, lw=1)
        sns.boxplot(z, x="Class", y=col, order=order, ax=ax, color="#cde2fb", linecolor=ACCENT,
                    width=0.6, fliersize=1.5)
        ax.set_title(f"{col}, z-scored within subject", loc="left")
        ax.set_xlabel("")
        ax.set_ylabel("within-subject z")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    savefig(fig, "06_physio_by_task")
    return z.groupby("Class")[cols].median().reindex(order)


# 7. Feature distributions by class ---------------------------------------------
def top_features_mi(X: pd.DataFrame, y, k: int = 8) -> pd.Series:
    Xf = X.fillna(X.median())
    mi = mutual_info_classif(Xf, y, random_state=SEED)
    return pd.Series(mi, index=X.columns).sort_values(ascending=False).head(k)


def fig_features_by_class(X: pd.DataFrame, y, groups, top: pd.Series) -> None:
    """Top-MI features, z-scored within subject, split by stress class."""
    Z = X[top.index].groupby(np.asarray(groups)).transform(lambda s: (s - s.mean()) / s.std())
    Z = Z.clip(-4, 4)
    Z["class"] = pd.Categorical(np.asarray(CLASS_NAMES)[np.asarray(y)], CLASS_NAMES)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    for ax, f in zip(axes.flat, top.index):
        sns.violinplot(Z, x="class", y=f, hue="class", palette=CLASS_COLORS, ax=ax, cut=0,
                       inner="quart", linewidth=1, legend=False)
        ax.set_title(f"{f}\nMI = {top[f]:.3f}", loc="left", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("within-subject z")
    fig.suptitle("Top-8 features by mutual information with stress class", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    savefig(fig, "07_features_by_class")


# 8. Between-subject offsets ------------------------------------------------------
def fig_per_subject(bio: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({"ID": bio.ID.astype(str), "Class": bio.Class, "hr": 60000 / bio.HRV_MeanNN})
    order = d.groupby("ID").hr.median().sort_values().index
    fig, ax = plt.subplots(figsize=(16, 4.5))
    sns.boxplot(d, x="ID", y="hr", order=order, ax=ax, color="#cde2fb", linecolor=ACCENT, width=0.6,
                fliersize=1.5)
    ax.set_title("Heart rate per subject, sorted by median",
                 loc="left")
    ax.set_xlabel("subject")
    ax.set_ylabel("heart rate (bpm)")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    savefig(fig, "08_per_subject_hr")
    within = d.groupby(["ID", "Class"]).hr.mean().groupby("ID").std().mean()
    between = d.groupby("ID").hr.mean().std()
    return pd.Series({"between_subject_sd": between, "mean_within_subject_task_sd": within})


# 9. Correlation structure ----------------------------------------------------------
def fig_correlation(X: pd.DataFrame, title: str, name: str) -> float:
    """Clustered Spearman correlation heatmap; returns the share of |r| > 0.8 pairs."""
    C = X.corr(method="spearman").fillna(0)
    D = squareform(1 - C.abs().to_numpy(), checks=False)
    order = leaves_list(linkage(D, "average"))
    C = C.iloc[order, order]
    fig, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(C, cmap=DIV, vmin=-1, vmax=1, center=0, ax=ax, xticklabels=False, yticklabels=False,
                cbar_kws={"label": "Spearman r", "shrink": 0.6})
    ax.set_title(f"{title}: {C.shape[0]} features, clustered", loc="left")
    savefig(fig, name)
    iu = np.triu_indices_from(C, 1)
    return float((C.abs().to_numpy()[iu] > 0.8).mean())


# 10. Pairplot + missingness -----------------------------------------------------------
def fig_pairplot(X: pd.DataFrame, y, groups, feats: list[str]) -> None:
    Z = X[feats].groupby(np.asarray(groups)).transform(lambda s: (s - s.mean()) / s.std()).clip(-4, 4)
    Z["class"] = pd.Categorical(np.asarray(CLASS_NAMES)[np.asarray(y)], CLASS_NAMES)
    g = sns.pairplot(Z, hue="class", palette=CLASS_COLORS, corner=True, plot_kws={"s": 10, "alpha": 0.5},
                     diag_kind="kde")
    g.figure.suptitle("Top-4 MI features (within-subject z) by stress class", x=0.01, ha="left",
                      fontweight="bold", y=1.02)
    savefig(g.figure, "10_pairplot")


def fig_missing_outliers(bio_raw: pd.DataFrame, bio_clean: pd.DataFrame) -> pd.DataFrame:
    feats = schema.feature_columns(bio_raw.columns, "physio")
    miss = bio_clean[feats].isna().mean()
    by_mod = miss.groupby([schema.modality_of(c) for c in feats]).mean()
    out_of_bounds = {c: int((bio_raw[c].notna() & bio_clean[c].isna()).sum()) for c in schema.BOUNDS}
    hr = 60000 / bio_raw.HRV_MeanNN
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [3, 2]})
    worst = miss.sort_values(ascending=False).head(20)
    a.barh(worst.index[::-1], worst.values[::-1] * 100, color=ACCENT, height=0.6)
    a.set_title("Most-missing physio features (% of windows)", loc="left")
    a.grid(axis="x", color=GRID)
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", labelsize=8)
    b.hist(hr.dropna(), bins=60, color=ACCENT, edgecolor=SURFACE)
    for v in (30, 220):
        b.axvline(v, color="#d03b3b", lw=1.5, ls="--")
    b.text(220, b.get_ylim()[1] * 0.9, " bounds 30-220 bpm", color=INK_2, fontsize=9)
    b.set_title("Heart rate per window, with plausibility bounds", loc="left")
    b.set_xlabel("bpm")
    fig.tight_layout()
    savefig(fig, "11_missing_outliers")
    print("windows set to NaN by physiological bounds:", out_of_bounds)
    return by_mod.rename("mean_missing_share").to_frame()
