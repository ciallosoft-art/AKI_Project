"""Supplementary repeated nested cross-validation (performance stability only).

Each repeat r runs exactly the same 5 x 3 nested CV procedure as the primary run,
with `repeat_seed = seed + 1000 * r` used wherever the primary run uses `seed`
(outer split, inner splits = repeat_seed + outer_fold, RandomizedSearchCV sampling,
estimator random_state). Repeat 0 therefore *is* the primary run (seed 42) and
its results are reused, not recomputed.

Aggregation rules (TASK.md section 6):
* every repeat yields one complete set of 256 OOF predictions; metrics are computed
  per repeat (5-fold mean, pooled OOF) and then summarised ACROSS repeats;
* the 10 x 256 predictions are never pooled as if they came from independent
  patients, and no confidence interval is built from repeats or from the 50 folds;
* the SD across repeats only describes partition-to-partition variability on the
  same 256 samples (it under-states sampling uncertainty);
* the candidate best model stays the one chosen by the pre-specified rule on the
  primary run; repeats are used to describe ranking stability, not to re-select.
No models from the repeats are saved (hand-over models come from the primary run).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import evaluate as E
from .models import FIT_COST, model_role
from .train import N_OUTER, outer_job, outer_splits

REPEAT_SEED_STEP = 1000
COST = FIT_COST


def repeat_seed(seed: int, r: int) -> int:
    return seed + REPEAT_SEED_STEP * r


def _slim(o: dict, r: int) -> dict:
    return {"repeat": r, "model": o["model"], "outer_fold": o["outer_fold"], "val_idx": o["val_idx"],
            "y_prob": o["y_prob"], "best_params": o["best_params"], "inner_best_auroc": o["inner_best_auroc"],
            "warnings": o["warnings"], "fit_seconds": o["fit_seconds"]}


def repeated_job(spec, X, y, tr, va, fold, rseed, r):
    """One (repeat, model, outer fold); the fitted estimator is dropped to keep memory small."""
    return _slim(outer_job(spec, X, y, tr, va, fold, rseed), r)


def rank_formal(df: pd.DataFrame, roles=("formal",)) -> dict:
    """Same pre-specified rule as the primary run: mean AUROC desc, then AP desc, then Brier asc."""
    f = df[df.role.isin(roles)].sort_values(["auroc_cv_mean", "ap_cv_mean", "brier_cv_mean"],
                                            ascending=[False, False, True])
    return {m: i + 1 for i, m in enumerate(f.model)}


def run_repeated_cv(X, y, row_id, specs, models, seed, n_repeats, n_jobs, primary: dict,
                    out_dir: Path, fig_dir: Path, leader: str | None, log, subtitle: str) -> dict:
    t0 = time.time()
    rdir = out_dir / "repeated_cv"
    rdir.mkdir(parents=True, exist_ok=True)
    seeds = [repeat_seed(seed, r) for r in range(n_repeats)]
    splits = {r: outer_splits(y, s) for r, s in enumerate(seeds)}

    split_frames = []
    for r, sp in splits.items():
        fold_of = np.zeros(len(y), dtype=int)
        for k, (tr, va) in enumerate(sp, start=1):
            assert len(np.intersect1d(tr, va)) == 0 and (fold_of[va] == 0).all()
            fold_of[va] = k
        assert (fold_of > 0).all()
        split_frames.append(pd.DataFrame({"repeat": r, "repeat_seed": seeds[r], "row_id": row_id,
                                          "outer_fold": fold_of}))
    split_df = pd.concat(split_frames, ignore_index=True)
    split_df.to_csv(rdir / "repeated_splits.csv", index=False)

    results = {(0, m, k): _slim(primary[(m, k)], 0) for m in models for k in range(1, N_OUTER + 1)}
    jobs = sorted([(r, m, k) for r in range(1, n_repeats) for m in models for k in range(1, N_OUTER + 1)],
                  key=lambda t: (COST[t[1]], t[0], t[2]))
    log.info("Repeated nested CV: %d repeats (seeds %s); repeat 0 = primary run; %d new jobs ...",
             n_repeats, seeds, len(jobs))
    for o in Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(repeated_job)(specs[m], X, y, splits[r][k - 1][0], splits[r][k - 1][1], k, seeds[r], r)
            for r, m, k in jobs):
        results[(o["repeat"], o["model"], o["outer_fold"])] = o

    # ------------------------------------------------------------ per repeat
    oof_frames, fold_rows, rep_frames, bp_rows = [], [], [], []
    warn_totals: dict[str, dict[str, int]] = {}
    for r in range(n_repeats):
        fold_of = split_df.loc[split_df.repeat == r, "outer_fold"].to_numpy()
        rows = []
        for m in models:
            prob = np.full(len(y), np.nan)
            filled = np.zeros(len(y), dtype=int)
            fm_rows = []
            for k in range(1, N_OUTER + 1):
                o = results[(r, m, k)]
                va = o["val_idx"]
                prob[va] = o["y_prob"]
                filled[va] += 1
                met = E.compute_metrics(y[va], o["y_prob"])
                fm_rows.append({"repeat": r, "repeat_seed": seeds[r], "model": m, "outer_fold": k,
                                "n_train": len(y) - len(va), "n_val": len(va), **met,
                                "inner_best_auroc": o["inner_best_auroc"]})
                bp_rows.append({"repeat": r, "repeat_seed": seeds[r], "model": m, "outer_fold": k,
                                "params": json.dumps(o["best_params"], default=str, sort_keys=True),
                                "inner_cv_mean_auroc": o["inner_best_auroc"]})
                for msg, c in o["warnings"].items():
                    warn_totals.setdefault(m, {})
                    warn_totals[m][msg] = warn_totals[m].get(msg, 0) + c
            assert (filled == 1).all() and not np.isnan(prob).any() and ((prob >= 0) & (prob <= 1)).all()
            fold_rows += fm_rows
            oof_frames.append(pd.DataFrame({"repeat": r, "row_id": row_id, "outer_fold": fold_of, "model": m,
                                            "y_true": y, "y_prob": prob,
                                            "y_pred": (prob >= E.THRESHOLD).astype(int)}))
            fm = pd.DataFrame(fm_rows)
            om = E.compute_metrics(y, prob)
            row = {"repeat": r, "repeat_seed": seeds[r], "model": m, "role": model_role(m)}
            for met in E.METRICS:
                row[f"{met}_cv_mean"] = fm[met].mean()
                row[f"{met}_cv_std"] = fm[met].std(ddof=1)
                row[f"{met}_oof"] = om[met]
            rows.append(row)
        rc = pd.DataFrame(rows)
        rc["rank_in_repeat"] = rc.model.map(rank_formal(rc))
        rc["rank_in_repeat_all_descriptive"] = rc.model.map(rank_formal(rc, ("formal", "supplementary")))
        rep_frames.append(rc)

    oof = pd.concat(oof_frames, ignore_index=True)
    oof.to_csv(rdir / "repeated_oof_predictions.csv", index=False)
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(rdir / "repeated_fold_metrics.csv", index=False)
    rep = pd.concat(rep_frames, ignore_index=True)
    rep.to_csv(rdir / "repeated_repeat_metrics.csv", index=False)
    pd.DataFrame(bp_rows).to_csv(rdir / "repeated_best_params.csv", index=False)

    # ------------------------------------------------------------ across repeats
    formal = [m for m in models if model_role(m) == "formal"]
    non_baseline = [m for m in models if model_role(m) != "baseline"]
    summ_rows = []
    for m in models:
        d = rep[rep.model == m]
        row = {"model": m, "role": model_role(m), "n_repeats": len(d)}
        for met in E.METRICS:
            row[f"{met}_repeat_mean"] = d[f"{met}_cv_mean"].mean()
            row[f"{met}_repeat_sd"] = d[f"{met}_cv_mean"].std(ddof=1)
            row[f"{met}_repeat_min"] = d[f"{met}_cv_mean"].min()
            row[f"{met}_repeat_max"] = d[f"{met}_cv_mean"].max()
            row[f"{met}_oof_repeat_mean"] = d[f"{met}_oof"].mean()
            row[f"{met}_oof_repeat_sd"] = d[f"{met}_oof"].std(ddof=1)
        row["auroc_mean_within_repeat_fold_sd"] = d.auroc_cv_std.mean()
        row["auroc_primary_cv_mean"] = d.loc[d.repeat == 0, "auroc_cv_mean"].iloc[0]
        if m in formal:
            ranks = d.rank_in_repeat.astype(int)
            row["mean_rank"] = ranks.mean()
            row["median_rank"] = ranks.median()
            row["n_rank_1"] = int((ranks == 1).sum())
            row["primary_rank"] = int(d.loc[d.repeat == 0, "rank_in_repeat"].iloc[0])
        if m in non_baseline:
            ranks_all = d.rank_in_repeat_all_descriptive.astype(int)
            row["mean_rank_all_descriptive"] = ranks_all.mean()
            row["n_rank_1_all_descriptive"] = int((ranks_all == 1).sum())
        summ_rows.append(row)
    summ = pd.DataFrame(summ_rows)
    order = (summ[summ.role == "formal"].sort_values(["auroc_repeat_mean", "ap_repeat_mean", "brier_repeat_mean"],
                                                     ascending=[False, False, True]).model.tolist())
    summ["order_by_repeat_mean_auroc"] = summ.model.map({m: i + 1 for i, m in enumerate(order)})
    order_all = (summ[summ.role != "baseline"].sort_values(["auroc_repeat_mean", "ap_repeat_mean",
                                                            "brier_repeat_mean"], ascending=[False, False, True])
                 .model.tolist())
    summ["order_all_by_repeat_mean_auroc_descriptive"] = summ.model.map({m: i + 1 for i, m in enumerate(order_all)})
    summ["is_primary_candidate_best"] = summ.model == leader
    summ["_sort"] = [r.order_by_repeat_mean_auroc if r.role == "formal" else
                     (100 + r.order_all_by_repeat_mean_auroc_descriptive if r.role == "supplementary" else 1000)
                     for r in summ.itertuples()]
    summ = summ.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)
    summ.to_csv(rdir / "repeated_summary.csv", index=False)

    rank_counts = (rep[rep.role == "formal"].pivot_table(index="model", columns="rank_in_repeat", values="repeat",
                                                         aggfunc="count", fill_value=0)
                   .reindex(index=order, columns=range(1, len(formal) + 1), fill_value=0))
    rank_counts.columns = [f"rank_{c}" for c in rank_counts.columns]
    rank_counts.index.name = "model"
    rank_counts.to_csv(rdir / "repeated_rank_counts.csv")
    rank_counts_all = (rep[rep.role != "baseline"]
                       .pivot_table(index="model", columns="rank_in_repeat_all_descriptive", values="repeat",
                                    aggfunc="count", fill_value=0)
                       .reindex(index=order_all, columns=range(1, len(non_baseline) + 1), fill_value=0))
    rank_counts_all.columns = [f"rank_{c}" for c in rank_counts_all.columns]
    rank_counts_all.index.name = "model"
    rank_counts_all.to_csv(rdir / "repeated_rank_counts_all_descriptive.csv")

    paired = []
    if leader:
        for ref in [x for x in ("LR", "ElasticNet_LR") if x in models and x != leader]:
            a = rep[rep.model == leader].set_index("repeat")
            b = rep[rep.model == ref].set_index("repeat")
            for met in ("auroc", "ap", "brier"):
                for scope in ("cv_mean", "oof"):
                    diff = a[f"{met}_{scope}"] - b[f"{met}_{scope}"]
                    better = (diff < 0) if met == "brier" else (diff > 0)
                    paired.append({"leader": leader, "reference": ref, "metric": met,
                                   "scope": "repeat-level 5-fold mean" if scope == "cv_mean" else "repeat-level pooled OOF",
                                   "mean_diff": diff.mean(), "sd_diff_across_repeats": diff.std(ddof=1),
                                   "min_diff": diff.min(), "max_diff": diff.max(),
                                   "n_repeats_leader_better": int(better.sum()), "n_repeats": len(diff),
                                   "per_repeat_diff": ";".join(f"{v:.4f}" for v in diff.to_numpy())})
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(rdir / "repeated_paired_differences.csv", index=False)

    zero_div = fold_metrics.loc[fold_metrics.zero_division != ""].groupby(["model", "zero_division"]).size()
    n_conv = sum(c for w in warn_totals.values() for msg, c in w.items() if msg.startswith("ConvergenceWarning"))
    warn_info = {"fit_warnings_by_model": warn_totals, "n_convergence_warnings": n_conv,
                 "zero_division_fold_counts": {f"{m}|{z}": int(c) for (m, z), c in zero_div.items()}}
    (rdir / "repeated_warnings.json").write_text(json.dumps(warn_info, indent=2), encoding="utf-8")

    sup = {m for m in models if model_role(m) == "supplementary"}
    E.plot_repeated_cv(rep, rank_counts, order_all, fig_dir, subtitle, n_repeats, leader,
                       order_formal=order, supplementary=sup)
    elapsed = round(time.time() - t0, 1)
    log.info("Repeated nested CV done in %.1f s; formal models by repeat-mean AUROC: %s; all non-baseline "
             "(descriptive): %s", elapsed, order, order_all)
    return {"n_repeats": n_repeats, "seeds": seeds, "summary": summ, "rank_counts": rank_counts,
            "rank_counts_all": rank_counts_all, "order_all": order_all,
            "paired": paired_df, "order": order, "warnings": warn_info, "elapsed_seconds": elapsed,
            "repeat_metrics": rep, "dir": rdir}
