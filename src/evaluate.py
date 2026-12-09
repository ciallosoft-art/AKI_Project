"""Performance metrics and performance-only figures (no interpretability plots)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

THRESHOLD = 0.5
METRICS = ["auroc", "ap", "accuracy", "balanced_accuracy", "precision", "recall",
           "specificity", "f1", "brier"]
METRIC_LABELS = {
    "auroc": "AUROC", "ap": "AUPRC (AP)", "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced Accuracy", "precision": "Precision",
    "recall": "Recall / Sensitivity", "specificity": "Specificity", "f1": "F1-score",
    "brier": "Brier Score",
}
CM_KEYS = ["tn", "fp", "fn", "tp"]

# Reference categorical palette (pre-validated adjacent order), neutral grey for the baseline.
MODEL_COLORS = {
    "LR": "#257de0", "ElasticNet_LR": "#f47230", "SVM": "#00b894",
    "RF": "#f2a600", "GBDT": "#ee7fac", "XGBoost": "#008a17", "Dummy": "#9c9c9c",
    # supplementary models: palette slots 7-8, plus a darker step of RF's (bagging) hue for ExtraTrees.
    # They are drawn in their own panel (never more than 8 hues in one view) with distinct line styles.
    "LDA": "#6a4ce2", "KNN": "#ec4647", "ExtraTrees": "#a86f00",
}
SUPPLEMENTARY_MARK = "\u2020"  # dagger appended to supplementary model labels
MODEL_LINESTYLES = {
    "LR": "-", "ElasticNet_LR": (0, (6, 2)), "SVM": (0, (1, 1.5)),
    "RF": (0, (6, 2, 1, 2)), "GBDT": (0, (3, 1.5)), "XGBoost": (0, (8, 2, 1, 2, 1, 2)),
    "Dummy": (0, (2, 3)),
    "LDA": (0, (5, 1, 1, 1)), "KNN": (0, (1, 2)), "ExtraTrees": (0, (4, 1, 4, 1, 1, 1)),
}


def label_of(m: str, supplementary: set | None = None) -> str:
    return f"{m}{SUPPLEMENTARY_MARK}" if supplementary and m in supplementary else m
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
REF = "#8a8a8a"


def predict_positive_proba(model, X) -> np.ndarray:
    """Positive-class (label 1) probability, with an explicit class-order check."""
    classes = list(model.classes_)
    if sorted(classes) != [0, 1]:
        raise ValueError(f"Unexpected classes_: {classes}")
    return model.predict_proba(X)[:, classes.index(1)]


def compute_metrics(y_true, y_prob, threshold: float = THRESHOLD) -> dict:
    """All metrics for one set of predictions.

    Threshold metrics use y_pred = 1(p >= threshold). Zero-division cases are set
    to 0.0 and flagged. AUROC and AP use probabilities only.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if np.isnan(y_prob).any():
        raise ValueError("NaN probabilities")
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    flags = []

    def div(a, b, name):
        if b == 0:
            flags.append(name)
            return 0.0
        return a / b

    precision = div(tp, tp + fp, "precision")
    recall = div(tp, tp + fn, "recall")
    specificity = div(tn, tn + fp, "specificity")
    f1 = div(2 * tp, 2 * tp + fp + fn, "f1")
    both_classes = len(np.unique(y_true)) == 2
    out = {
        "n": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "auroc": float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        "ap": float(average_precision_score(y_true, y_prob)) if both_classes else float("nan"),
        "accuracy": float((tp + tn) / len(y_true)),
        "balanced_accuracy": float((recall + specificity) / 2),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_pred_pos": int(y_pred.sum()),
        "zero_division": ";".join(flags),
    }
    return out


# ----------------------------------------------------------------------------- plotting

def _style_axes(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, width=0.6)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def _save(fig, out_dir: Path, name: str, pdf: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    if pdf:
        fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=7.5, labelcolor=INK, handlelength=3.2, **kw)
    return leg


def _curve_panels(supplementary: list[str]):
    if supplementary:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2))
        return fig, list(axes)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    return fig, [ax]


def _draw_curve(ax, kind: str, d: pd.DataFrame, m: str, label: str, lw: float = 1.8, alpha: float = 1.0):
    if kind == "roc":
        x, yv, _ = roc_curve(d.y_true, d.y_prob)
        score = roc_auc_score(d.y_true, d.y_prob)
        ax.plot(x, yv, color=MODEL_COLORS[m], ls=MODEL_LINESTYLES[m], lw=lw, alpha=alpha,
                label=f"{label} (AUROC = {score:.3f})", solid_capstyle="round")
    else:
        prec, rec, _ = precision_recall_curve(d.y_true, d.y_prob)
        score = average_precision_score(d.y_true, d.y_prob)
        ax.step(rec, prec, where="post", color=MODEL_COLORS[m], ls=MODEL_LINESTYLES[m], lw=lw, alpha=alpha,
                label=f"{label} (AP = {score:.3f})")


def _plot_curves(kind: str, oof: pd.DataFrame, formal: list[str], baseline: list[str], supplementary: list[str],
                 reference: str | None, out_dir: Path, subtitle: str, positive_rate: float | None = None):
    fig, axes = _curve_panels(supplementary)
    groups = [("Pre-specified models", formal + baseline)]
    if supplementary:
        groups.append((f"Supplementary models ({SUPPLEMENTARY_MARK}, added post hoc)", supplementary))
    for ax, (title, models) in zip(axes, groups):
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=REF, lw=1, ls=(0, (4, 3)), label="Random (AUROC = 0.500)")
        else:
            ax.axhline(positive_rate, color=REF, lw=1, ls=(0, (4, 3)), label=f"Positive rate = {positive_rate:.4f}")
        if ax is not axes[0] and reference:
            _draw_curve(ax, kind, oof[oof.model == reference], reference,
                        f"{reference} [candidate best; reference]", lw=1.2, alpha=0.55)
        for m in models:
            lab = label_of(m, set(supplementary))
            _draw_curve(ax, kind, oof[oof.model == m], m, lab, lw=1.2 if m in baseline else 1.8)
        ax.set_xlim(-0.01, 1.01)
        if kind == "roc":
            ax.set_ylim(-0.01, 1.01)
            ax.set_aspect("equal")
            ax.set_xlabel("False positive rate (1 - specificity)")
            ax.set_ylabel("True positive rate (sensitivity)")
        else:
            ax.set_ylim(-0.01, 1.03)
            ax.set_xlabel("Recall (sensitivity)")
            ax.set_ylabel("Precision")
        ax.set_title(title, fontsize=9.5, loc="left")
        _style_axes(ax)
        _legend(ax, loc="lower right" if kind == "roc" else "upper right")
    name = "ROC curves" if kind == "roc" else "Precision-recall curves"
    fig.suptitle(f"{name} - pooled out-of-fold predictions", fontsize=10.5, x=0.01, ha="left", color=INK)
    note = subtitle
    if kind == "pr":
        note += "\nAP = average_precision_score (step-wise Average Precision, no interpolation)."
    fig.text(0.01, -0.01, note, fontsize=6.8, color=INK_2, ha="left", va="top")
    fig.tight_layout()
    _save(fig, out_dir, "roc_curves" if kind == "roc" else "pr_curves")


def plot_roc(oof, formal, baseline, supplementary, reference, out_dir: Path, subtitle: str):
    _plot_curves("roc", oof, formal, baseline, supplementary, reference, out_dir, subtitle)


def plot_pr(oof, formal, baseline, supplementary, reference, out_dir: Path, positive_rate: float, subtitle: str):
    _plot_curves("pr", oof, formal, baseline, supplementary, reference, out_dir, subtitle, positive_rate)


def plot_model_comparison(comp: pd.DataFrame, models_ranked: list[str], out_dir: Path,
                          positive_rate: float, subtitle: str, supplementary: set | None = None):
    """Small multiples: one panel per metric, horizontal bars = 5-fold mean, error bar = fold SD."""
    metrics = [("auroc", 0.5, "Random = 0.5"), ("ap", positive_rate, f"Positive rate = {positive_rate:.3f}"),
               ("f1", None, None), ("balanced_accuracy", 0.5, "Chance = 0.5")]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 1.6 + 0.33 * len(models_ranked)), sharey=True)
    y = np.arange(len(models_ranked))
    for ax, (metric, ref, ref_label) in zip(axes, metrics):
        means = comp.set_index("model").loc[models_ranked, f"{metric}_cv_mean"].to_numpy()
        sds = comp.set_index("model").loc[models_ranked, f"{metric}_cv_std"].to_numpy()
        colors = [MODEL_COLORS[m] for m in models_ranked]
        ax.barh(y, means, height=0.5, color=colors, edgecolor="white", linewidth=1.0, zorder=2)
        ax.errorbar(means, y, xerr=sds, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=3)
        for yi, (mu, sd) in enumerate(zip(means, sds)):
            ax.text(min(mu + sd + 0.02, 1.0), yi, f"{mu:.3f}", va="center", ha="left", fontsize=7, color=INK)
        if ref is not None:
            ax.axvline(ref, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.text(ref, -0.72, ref_label, fontsize=6.5, color=INK_2, ha="center", va="center",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        ax.set_ylim(len(models_ranked) - 0.5, -1.0)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(METRIC_LABELS[metric], fontsize=9.5, loc="left")
        ax.set_xlabel("5-fold mean ± SD")
        _style_axes(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.grid(False, axis="y")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label_of(m, supplementary) for m in models_ranked], fontsize=8, color=INK)
    fig.suptitle("Outer-fold performance (nested CV, 5 outer x 3 inner); models ordered by mean AUROC",
                 fontsize=10.5, x=0.01, ha="left", color=INK)
    sup_note = (f" {SUPPLEMENTARY_MARK} = supplementary model added post hoc (not eligible as candidate best)."
                if supplementary else "")
    fig.text(0.01, -0.02, subtitle + " Error bars are the between-fold standard deviation (ddof=1), "
             "not confidence intervals. Threshold metrics use p >= 0.5." + sup_note,
             fontsize=6.8, color=INK_2, ha="left", va="top")
    fig.tight_layout()
    _save(fig, out_dir, "model_comparison")


def plot_confusion(cm_counts: dict, model: str, out_dir: Path, subtitle: str):
    cm = np.array([[cm_counts["tn"], cm_counts["fp"]], [cm_counts["fn"], cm_counts["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.9))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#9dc8f7", "#257de0", "#0e3d7e"])
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.sum() * 0.75)
    names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color = "white" if val > cm.sum() * 0.35 else INK
            ax.text(j, i, f"{names[i][j]}\n{val}", ha="center", va="center", fontsize=12, color=color)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted 0", "Predicted 1"], fontsize=8.5, color=INK)
    ax.set_yticklabels(["True 0", "True 1"], fontsize=8.5, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"{model} - OOF confusion matrix (threshold 0.5)", fontsize=9.5, loc="left", color=INK)
    fig.text(0.01, -0.01, subtitle + f"\nn = {cm.sum()}; label order [0, 1]; positive class = 1.",
             fontsize=6.8, color=INK_2, ha="left", va="top")
    _save(fig, out_dir, "confusion_matrix_best")


def plot_repeated_cv(rep: pd.DataFrame, rank_counts: pd.DataFrame, order: list[str], out_dir: Path,
                     subtitle: str, n_repeats: int, leader: str | None, order_formal: list[str] | None = None,
                     supplementary: set | None = None):
    """Left: repeat-level 5-fold mean AUROC per model (one dot per repeat). Right: rank frequency."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(11.5, 0.55 * len(order) + 2.2),
                                  gridspec_kw={"width_ratios": [1.45, 1]})
    offsets = np.linspace(-0.18, 0.18, n_repeats)
    for i, m in enumerate(order):
        d = rep[rep.model == m].sort_values("repeat")
        vals = d.auroc_cv_mean.to_numpy()
        ax.plot([vals.min(), vals.max()], [i, i], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        others = d.repeat.to_numpy() != 0
        ax.scatter(vals[others], i + offsets[others], s=34, color=MODEL_COLORS[m], edgecolor="white",
                   linewidth=1.0, zorder=3)
        ax.scatter(vals[~others], i + offsets[~others], s=46, color=MODEL_COLORS[m], edgecolor=INK,
                   linewidth=1.3, zorder=4)
        ax.plot([vals.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.6, zorder=5)
        ax.text(rep.auroc_cv_mean[rep.role != "baseline"].max() + 0.012, i, f"{vals.mean():.3f}",
                va="center", ha="left", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{m}*" if m == leader else label_of(m, supplementary) for m in order],
                       fontsize=8.5, color=INK)
    ax.set_ylim(len(order) - 0.5, -1.35)
    lo = rep.auroc_cv_mean[rep.role != "baseline"].min()
    hi = rep.auroc_cv_mean[rep.role != "baseline"].max()
    ax.set_xlim(lo - 0.015, hi + 0.04)
    ax.set_xlabel("Repeat-level 5-fold mean AUROC")
    ax.set_title(f"AUROC across {n_repeats} repeats of nested CV", fontsize=9.5, loc="left")
    _style_axes(ax)
    ax.grid(False, axis="y")
    handles = [Line2D([], [], ls="", marker="o", ms=6, mfc=REF, mec="white", label="One repeat"),
               Line2D([], [], ls="", marker="o", ms=7, mfc=REF, mec=INK, mew=1.3, label="Repeat 0 = primary run"),
               Line2D([], [], color=INK, lw=1.6, label="Mean over repeats")]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper left", ncol=3, labelcolor=INK,
              borderaxespad=0.3, columnspacing=1.2)

    order_formal = order_formal or order
    counts = rank_counts.loc[order_formal].to_numpy()
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#9dc8f7", "#257de0", "#0e3d7e"])
    axr.imshow(counts, cmap=cmap, vmin=0, vmax=n_repeats, aspect="auto")
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            v = counts[i, j]
            axr.text(j, i, str(v) if v else "·", ha="center", va="center", fontsize=8.5,
                     color="white" if v > 0.55 * n_repeats else INK)
    axr.set_xticks(range(counts.shape[1]))
    axr.set_xticklabels([str(j + 1) for j in range(counts.shape[1])], fontsize=8, color=INK)
    axr.set_yticks(range(len(order_formal)))
    axr.set_yticklabels(order_formal, fontsize=8.5, color=INK)
    axr.set_xlabel(f"Rank among the {len(order_formal)} pre-specified models", color=INK_2)
    axr.set_title(f"Number of repeats at each rank (of {n_repeats})", fontsize=9.5, loc="left", color=INK)
    axr.tick_params(length=0)
    for s in axr.spines.values():
        s.set_visible(False)
    fig.suptitle("Supplementary repeated nested CV (5 outer x 3 inner per repeat)", fontsize=10.5,
                 x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.01, subtitle + " Each dot is the 5-fold mean AUROC of one repeat (a different random "
             "partition of the same 256 samples).\nThe spread describes partition variability only; it is not a "
             "confidence interval. * = candidate best model chosen on the primary run. Dummy omitted (0.500)."
             + (f" {SUPPLEMENTARY_MARK} = supplementary model added post hoc." if supplementary else ""),
             fontsize=6.8, color=INK_2, ha="left", va="top")
    fig.tight_layout()
    _save(fig, out_dir, "repeated_cv_auroc")


def plot_calibration(oof: pd.DataFrame, models: list[str], out_dir: Path, subtitle: str, n_bins: int = 5,
                     supplementary: set | None = None):
    ncols = 3
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.5, 3.6 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, m in zip(axes, models):
        d = oof[oof.model == m]
        frac_pos, mean_pred = calibration_curve(d.y_true, d.y_prob, n_bins=n_bins, strategy="quantile")
        brier = brier_score_loss(d.y_true, d.y_prob)
        ax.plot([0, 1], [0, 1], color=REF, lw=1, ls=(0, (4, 3)))
        ax.plot(mean_pred, frac_pos, color=MODEL_COLORS[m], lw=1.8, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.set_title(f"{label_of(m, supplementary)}  (Brier = {brier:.3f})", fontsize=9, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        _style_axes(ax)
    for ax in axes[len(models):]:
        ax.set_visible(False)
    for ax in axes[(nrows - 1) * ncols:]:
        ax.set_xlabel("Mean predicted probability")
    for ax in axes[::ncols]:
        ax.set_ylabel("Observed fraction of positives")
    fig.suptitle(f"Calibration of pooled OOF probabilities ({n_bins} quantile bins per model)",
                 fontsize=10.5, x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.01, subtitle + f" Small sample (n = {oof.row_id.nunique()}, ~"
             f"{oof.row_id.nunique() // n_bins} per bin): bin estimates are noisy. Performance evaluation "
             "only; no recalibration model was fitted."
             + (f" {SUPPLEMENTARY_MARK} = supplementary model added post hoc." if supplementary else ""),
             fontsize=6.8, color=INK_2, ha="left", va="top")
    fig.tight_layout()
    _save(fig, out_dir, "calibration_curves")
