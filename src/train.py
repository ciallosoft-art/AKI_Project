"""Nested stratified cross-validation, full-data refit and hand-over artefacts.

Usage:
    python -m src.train --data aki.xlsx --output outputs --seed 42
    python -m src.train --smoke --output <tmp_dir>      # pipeline check only, NOT results
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from . import data as D
from . import evaluate as E
from .models import (BASELINE_MODELS, FIT_COST, MODEL_ORDER, MODEL_STEP, SUPPLEMENTARY_MODELS, ModelSpec,
                     describe_pipeline, get_model_specs, model_role)

LOG = logging.getLogger("aki")
N_OUTER = 5
N_INNER = 3
KEY_PACKAGES = ["numpy", "pandas", "openpyxl", "scikit-learn", "scipy", "matplotlib", "seaborn",
                "joblib", "threadpoolctl", "xgboost", "pytest"]


# ----------------------------------------------------------------------------- helpers

def auc_proba_scorer(estimator, X, y) -> float:
    """Inner-CV scoring: ROC AUC computed from the positive-class probability."""
    return roc_auc_score(y, E.predict_positive_proba(estimator, X))


def outer_splits(y: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(np.zeros(len(y)), y)]


def inner_seed_for(seed: int, outer_fold: int) -> int:
    """Inner StratifiedKFold seed: seed + outer_fold (outer_fold = 1..5); full refit uses seed + 0."""
    return seed + outer_fold


def inner_splits(y_sub: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner splits (indices relative to the subset), shared by all models of one outer fold."""
    skf = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(np.zeros(len(y_sub)), y_sub)]


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    return str(o)


def write_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def clean_params(params: dict) -> dict:
    return {k: (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in params.items()}


def fit_with_search(spec: ModelSpec, X: pd.DataFrame, y: np.ndarray, cv, seed: int) -> dict:
    """Tune (inner CV) and refit one model on (X, y). Runs in a worker process.

    All warnings raised during inner fits and the refit are recorded.
    """
    t0 = time.time()
    # BLAS/OpenMP pinned to 1 thread so results are bit-identical whatever --n-jobs is.
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        pipe = spec.build(seed)
        if spec.search == "none":
            pipe.fit(X, y)
            best, best_params, best_score, cv_results = pipe, {}, None, None
        else:
            common = dict(scoring=auc_proba_scorer, cv=cv, refit=True, n_jobs=1, error_score="raise")
            if spec.search == "grid":
                search = GridSearchCV(pipe, spec.param_space, **common)
            else:
                search = RandomizedSearchCV(pipe, spec.param_space, n_iter=spec.n_iter,
                                            random_state=seed, **common)
            search.fit(X, y)
            best = search.best_estimator_
            best_params = clean_params(search.best_params_)
            best_score = float(search.best_score_)
            res = pd.DataFrame(search.cv_results_)
            cv_results = pd.DataFrame({
                "params": res["params"].apply(lambda p: json.dumps(clean_params(p), default=str)),
                "mean_inner_auroc": res["mean_test_score"],
                "std_inner_auroc": res["std_test_score"],
                "rank": res["rank_test_score"],
            })
    warn_counts = Counter(f"{w.category.__name__}: {str(w.message).splitlines()[0][:300]}" for w in caught)
    est = best.named_steps[MODEL_STEP]
    diag = {"classes_": [int(c) for c in est.classes_]}
    if hasattr(est, "n_iter_") and hasattr(est, "max_iter"):
        n_iter = int(np.max(est.n_iter_))
        diag.update(n_iter=n_iter, max_iter=int(est.max_iter))
        if est.max_iter > 0:  # SVC uses max_iter=-1 (no limit; libsvm stops at its tolerance)
            diag["reached_max_iter"] = n_iter >= est.max_iter
    return {
        "model": spec.name, "estimator": best, "best_params": best_params,
        "inner_best_auroc": best_score, "cv_results": cv_results,
        "warnings": dict(warn_counts), "diagnostics": diag, "fit_seconds": round(time.time() - t0, 2),
    }


def outer_job(spec: ModelSpec, X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
              fold: int, seed: int) -> dict:
    """One (model, outer fold): tune on the outer-training part only, predict the validation part."""
    X_tr, y_tr = X.iloc[tr], y[tr]
    cv = inner_splits(y_tr, inner_seed_for(seed, fold))
    out = fit_with_search(spec, X_tr, y_tr, cv, seed)
    X_va = X.iloc[va]
    with threadpool_limits(limits=1):
        prob = E.predict_positive_proba(out["estimator"], X_va)
    est = out["estimator"]
    if hasattr(est, "decision_function"):
        rho = spearmanr(est.decision_function(X_va), prob).statistic
        out["diagnostics"]["proba_vs_decision_spearman"] = float(rho)
    out.update(outer_fold=fold, val_idx=va, y_prob=prob)
    return out


def full_job(spec: ModelSpec, X: pd.DataFrame, y: np.ndarray, seed: int) -> dict:
    cv = inner_splits(y, inner_seed_for(seed, 0))
    out = fit_with_search(spec, X, y, cv, seed)
    out["outer_fold"] = "full"
    return out


def environment_text() -> str:
    from importlib.metadata import PackageNotFoundError, version
    lines = [f"python: {sys.version.split()[0]} ({sys.version})",
             f"executable: {sys.executable}",
             f"platform: {platform.platform()}",
             f"machine: {platform.machine()}", "", "# key packages (importlib.metadata)"]
    for p in KEY_PACKAGES:
        try:
            lines.append(f"{p}=={version(p)}")
        except PackageNotFoundError:
            lines.append(f"{p}: NOT INSTALLED")
    lines += ["", "# pip freeze"]
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                text=True, timeout=120).stdout.strip()
    except Exception as exc:  # pragma: no cover
        freeze = f"pip freeze failed: {exc}"
    lines.append(freeze)
    return "\n".join(lines) + "\n"


def package_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0]}
    for p in KEY_PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


# ----------------------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="AKI nested-CV model training (performance only).")
    ap.add_argument("--data", default="aki.xlsx", help="Path to the Excel data file")
    ap.add_argument("--sheet", default="Sheet1")
    ap.add_argument("--output", default="outputs", help="Output directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=-1, help="Parallel (model, fold) jobs; results do not depend on it")
    ap.add_argument("--models", nargs="*", default=None, help=f"Subset of {MODEL_ORDER}")
    ap.add_argument("--n-repeats", type=int, default=10,
                    help="Supplementary repeated nested CV: number of repeats incl. the primary run (0/1 = off)")
    ap.add_argument("--smoke", action="store_true",
                    help="Reduced tree-model search spaces for a quick pipeline check (NOT formal results)")
    return ap.parse_args(argv)


def setup_logging(out: Path):
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out / "train_log.txt", "w", "utf-8")):
        h.setFormatter(fmt)
        LOG.addHandler(h)


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    out = Path(args.output)
    fig_dir, model_dir, fold_dir = out / "figures", out / "models", out / "models" / "folds"
    for d in (out, fig_dir, model_dir, fold_dir):
        d.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    mode = "smoke" if args.smoke else "full"
    LOG.info("Mode: %s | seed=%d | output=%s", mode, args.seed, out)
    if args.smoke:
        LOG.info("SMOKE RUN: reduced search spaces; outputs are pipeline checks, NOT experimental results.")

    # ---------------------------------------------------------------- data
    data_path = Path(args.data)
    sha_before = D.sha256_file(data_path)
    df = D.load_raw(data_path, args.sheet)
    summary = D.validate(df)
    summary.update(data_file=data_path.as_posix(), sheet=args.sheet, sha256=sha_before)
    if not summary["matches_expected"]:
        LOG.warning("Data differ from TASK.md facts: %s", summary["differences_from_expected"])
    X, y, row_id = D.get_xy(df)
    assert X.shape == (len(df), 46) and list(X.columns) == D.FEATURES
    summary["feature_matrix_shape"] = list(X.shape)
    write_json(summary, out / "data_summary.json")
    LOG.info("Data: X %s, positives %d/%d, sha256 %s", X.shape, y.sum(), len(y), sha_before[:16])

    specs = get_model_specs(smoke=args.smoke)
    models = [m for m in MODEL_ORDER if args.models is None or m in args.models]
    formal = [m for m in models if model_role(m) == "formal"]
    supplementary = [m for m in models if model_role(m) == "supplementary"]
    baseline = [m for m in models if model_role(m) == "baseline"]

    # ---------------------------------------------------------------- splits
    splits = outer_splits(y, args.seed)
    fold_of = np.full(len(y), -1)
    for k, (tr, va) in enumerate(splits, start=1):
        assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(y)
        assert (fold_of[va] == -1).all()
        fold_of[va] = k
    assert (fold_of > 0).all()
    pd.DataFrame({"row_id": row_id, "outer_fold": fold_of}).to_csv(out / "splits.csv", index=False)

    inner_rows = []
    inner_cv_by_fold = {}
    for k, (tr, _) in enumerate(splits, start=1):
        cv = inner_splits(y[tr], inner_seed_for(args.seed, k))
        inner_cv_by_fold[k] = cv
        for j, (_, iva) in enumerate(cv, start=1):
            inner_rows += [{"stage": f"outer_fold_{k}", "outer_fold": k, "row_id": int(row_id[tr][i]),
                            "inner_fold": j} for i in iva]
    for j, (_, iva) in enumerate(inner_splits(y, inner_seed_for(args.seed, 0)), start=1):
        inner_rows += [{"stage": "full_refit", "outer_fold": 0, "row_id": int(row_id[i]), "inner_fold": j}
                       for i in iva]
    pd.DataFrame(inner_rows).to_csv(out / "inner_splits.csv", index=False)
    fold_details = []
    for k, (tr, va) in enumerate(splits, start=1):
        fold_details.append({
            "outer_fold": k, "n_train": int(len(tr)), "n_train_pos": int(y[tr].sum()),
            "n_val": int(len(va)), "n_val_pos": int(y[va].sum()),
            "inner_val_sizes": [int(len(iva)) for _, iva in inner_cv_by_fold[k]],
            "inner_train_sizes": [int(len(itr)) for itr, _ in inner_cv_by_fold[k]],
            "inner_val_pos": [int(y[tr][iva].sum()) for _, iva in inner_cv_by_fold[k]]})
    full_cv = inner_splits(y, inner_seed_for(args.seed, 0))
    full_refit_details = {"n_train": int(len(y)), "n_train_pos": int(y.sum()),
                          "inner_val_sizes": [int(len(iva)) for _, iva in full_cv],
                          "inner_train_sizes": [int(len(itr)) for itr, _ in full_cv],
                          "inner_val_pos": [int(y[iva].sum()) for _, iva in full_cv]}
    LOG.info("Outer fold sizes (val): %s", [len(va) for _, va in splits])

    # ---------------------------------------------------------------- nested CV
    cost = FIT_COST
    jobs = sorted([(m, k) for m in models for k in range(1, N_OUTER + 1)], key=lambda t: (cost[t[0]], t[1]))
    LOG.info("Running %d outer (model, fold) jobs with n_jobs=%d ...", len(jobs), args.n_jobs)
    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(outer_job)(specs[m], X, y, splits[k - 1][0], splits[k - 1][1], k, args.seed) for m, k in jobs)
    LOG.info("Nested CV done in %.1f s", time.time() - t0)
    res = {(r["model"], r["outer_fold"]): r for r in results}

    # ---------------------------------------------------------------- OOF + metrics
    oof_frames, fold_rows = [], []
    for m in models:
        prob = np.full(len(y), np.nan)
        filled = np.zeros(len(y), dtype=int)
        for k in range(1, N_OUTER + 1):
            r = res[(m, k)]
            va = r["val_idx"]
            prob[va] = r["y_prob"]
            filled[va] += 1
            met = E.compute_metrics(y[va], r["y_prob"])
            fold_rows.append({"model": m, "outer_fold": k, "n_train": len(y) - len(va), "n_val": len(va),
                              **met, "inner_best_auroc": r["inner_best_auroc"], "fit_seconds": r["fit_seconds"]})
        assert (filled == 1).all() and not np.isnan(prob).any() and ((prob >= 0) & (prob <= 1)).all()
        oof_frames.append(pd.DataFrame({"row_id": row_id, "outer_fold": fold_of, "model": m, "y_true": y,
                                        "y_prob": prob, "y_pred": (prob >= E.THRESHOLD).astype(int)}))
    oof = pd.concat(oof_frames, ignore_index=True)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(out / "fold_metrics.csv", index=False)

    comp_rows = []
    for m in models:
        fm = fold_metrics[fold_metrics.model == m]
        d = oof[oof.model == m]
        om = E.compute_metrics(d.y_true, d.y_prob)
        row = {"model": m, "role": model_role(m), "n_oof": len(d)}
        for met in E.METRICS:
            row[f"{met}_cv_mean"] = fm[met].mean()
            row[f"{met}_cv_std"] = fm[met].std(ddof=1)
            row[f"{met}_oof"] = om[met]
        for c in E.CM_KEYS:
            row[f"oof_{c}"] = om[c]
        row["oof_zero_division"] = om["zero_division"]
        row["folds_with_zero_division"] = int((fm["zero_division"] != "").sum())
        comp_rows.append(row)
    comp = pd.DataFrame(comp_rows)
    ranked = (comp[comp.role == "formal"]
              .sort_values(["auroc_cv_mean", "ap_cv_mean", "brier_cv_mean"], ascending=[False, False, True]))
    rank_map = {m: i + 1 for i, m in enumerate(ranked.model)}
    comp["rank_by_rule"] = comp.model.map(rank_map)
    # descriptive only: same rule applied to formal + supplementary models together
    ranked_all_nb = (comp[comp.role != "baseline"]
                     .sort_values(["auroc_cv_mean", "ap_cv_mean", "brier_cv_mean"], ascending=[False, False, True]))
    rank_all_map = {m: i + 1 for i, m in enumerate(ranked_all_nb.model)}
    comp["rank_all_non_baseline_descriptive"] = comp.model.map(rank_all_map)
    best_name = ranked.model.iloc[0] if len(ranked) else None
    comp["is_candidate_best"] = comp.model == best_name
    comp["_sort"] = [r.rank_by_rule if r.role == "formal" else
                     (100 + r.rank_all_non_baseline_descriptive if r.role == "supplementary" else 1000)
                     for r in comp.itertuples()]
    comp = comp.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)
    comp.to_csv(out / "model_comparison.csv", index=False)
    LOG.info("Ranking (outer 5-fold mean AUROC): %s", list(ranked.model))
    LOG.info("Candidate best model: %s", best_name)
    if supplementary:
        LOG.info("All non-baseline models by the same rule (descriptive): %s", list(ranked_all_nb.model))

    # leader vs regularised logistic regressions (paired by outer fold, descriptive only)
    paired = []
    if best_name:
        for ref in [r for r in ("LR", "ElasticNet_LR") if r in models and r != best_name]:
            a = fold_metrics[fold_metrics.model == best_name].set_index("outer_fold")
            b = fold_metrics[fold_metrics.model == ref].set_index("outer_fold")
            for met in ("auroc", "ap", "brier"):
                diff = a[met] - b[met]
                paired.append({"leader": best_name, "reference": ref, "metric": met,
                               "leader_cv_mean": a[met].mean(), "reference_cv_mean": b[met].mean(),
                               "mean_paired_diff": diff.mean(), "sd_paired_diff": diff.std(ddof=1),
                               "min_paired_diff": diff.min(), "max_paired_diff": diff.max(),
                               "folds_leader_better": int((diff < 0).sum() if met == "brier" else (diff > 0).sum()),
                               "n_folds": len(diff),
                               "per_fold_diff": ";".join(f"{v:.4f}" for v in diff.to_numpy()),
                               "oof_leader": comp.set_index("model").loc[best_name, f"{met}_oof"],
                               "oof_reference": comp.set_index("model").loc[ref, f"{met}_oof"]})
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(out / "leader_vs_regularized_lr.csv", index=False)

    # ---------------------------------------------------------------- save fold models
    fold_paths = {m: {} for m in models}
    for m in models:
        for k in range(1, N_OUTER + 1):
            p = fold_dir / f"{m}_fold_{k}.joblib"
            joblib.dump(res[(m, k)]["estimator"], p, compress=3)
            fold_paths[m][k] = p

    # ---------------------------------------------------------------- full-data refit (hand-over only)
    LOG.info("Full-data refit (3-fold inner tuning on all %d samples; NOT a performance estimate) ...", len(y))
    t0 = time.time()
    full_results = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(full_job)(specs[m], X, y, args.seed) for m in sorted(models, key=lambda m: cost[m]))
    full = {r["model"]: r for r in full_results}
    LOG.info("Full refit done in %.1f s", time.time() - t0)
    full_paths = {}
    for m in models:
        p = model_dir / f"{m}.joblib"
        joblib.dump(full[m]["estimator"], p, compress=3)
        full_paths[m] = p
    best_path = model_dir / "best_model.joblib"
    if best_name:
        joblib.dump(full[best_name]["estimator"], best_path, compress=3)

    # ---------------------------------------------------------------- reload checks
    reload_checks = {}
    X_check = X.iloc[:10]
    to_check = [(m, "full", full[m]["estimator"], full_paths[m]) for m in models]
    to_check += [(m, k, res[(m, k)]["estimator"], fold_paths[m][k]) for m in models for k in range(1, N_OUTER + 1)]
    if best_name:
        to_check.append(("best_model", "full", full[best_name]["estimator"], best_path))
    all_ok = True
    for m, k, est, p in to_check:
        loaded = joblib.load(p)
        before = E.predict_positive_proba(est, X_check)
        after = E.predict_positive_proba(loaded, X_check)
        ok = bool(np.array_equal(before, after))
        all_ok &= ok
        reload_checks[f"{m}|{k}"] = {"path": p.as_posix(), "identical_predict_proba_first_10_rows": ok,
                                     "max_abs_diff": float(np.max(np.abs(before - after)))}
    LOG.info("Reload checks (%d files): %s", len(reload_checks), "all identical" if all_ok else "MISMATCH")
    if not all_ok:
        raise RuntimeError("Reloaded model predictions differ from in-memory predictions")

    # ---------------------------------------------------------------- params, search logs, warnings
    best_params = {}
    for m in models:
        best_params[m] = {
            "param_name_convention": "Pipeline parameter names; apply with pipeline.set_params(**params)",
            "outer_folds": {str(k): {"params": res[(m, k)]["best_params"],
                                     "inner_cv_mean_auroc": res[(m, k)]["inner_best_auroc"]}
                            for k in range(1, N_OUTER + 1)},
            "full_refit": {"params": full[m]["best_params"], "inner_cv_mean_auroc": full[m]["inner_best_auroc"]},
        }
    write_json(best_params, out / "best_params.json")

    cvr = []
    for r in list(results) + list(full_results):
        if r["cv_results"] is not None:
            f = r["cv_results"].copy()
            f.insert(0, "stage", f"outer_fold_{r['outer_fold']}" if r["outer_fold"] != "full" else "full_refit")
            f.insert(0, "model", r["model"])
            cvr.append(f)
    if cvr:
        pd.concat(cvr, ignore_index=True).to_csv(out / "inner_cv_results.csv", index=False)

    warn_summary = {}
    for r in list(results) + list(full_results):
        stage = f"outer_fold_{r['outer_fold']}" if r["outer_fold"] != "full" else "full_refit"
        if r["warnings"]:
            warn_summary.setdefault(r["model"], {})[stage] = r["warnings"]
    diagnostics = {f"{r['model']}|{r['outer_fold']}": r["diagnostics"] for r in list(results) + list(full_results)}
    zero_div = fold_metrics.loc[fold_metrics.zero_division != "", ["model", "outer_fold", "zero_division"]]
    write_json({"fit_warnings_by_model_and_stage": warn_summary,
                "n_convergence_warnings": sum(v for st in warn_summary.values() for w in st.values()
                                              for msg, v in w.items() if msg.startswith("ConvergenceWarning")),
                "metric_zero_division_events": zero_div.to_dict(orient="records"),
                "zero_division_rule": "metric set to 0.0 when its denominator is 0 (recorded here)",
                "fitted_model_diagnostics": diagnostics}, out / "warnings_and_diagnostics.json")

    # ---------------------------------------------------------------- figures
    pos_rate = float(y.mean())
    sub = (f"Nested CV (5 outer x 3 inner, seed {args.seed}); n = {len(y)}; internal validation only."
           + ("  SMOKE RUN - NOT RESULTS." if args.smoke else ""))
    sup_set = set(supplementary)
    E.plot_roc(oof, list(ranked.model), baseline, supplementary, best_name, fig_dir, sub)
    E.plot_pr(oof, list(ranked.model), baseline, supplementary, best_name, fig_dir, pos_rate, sub)
    ranked_all = list(ranked_all_nb.model) + baseline
    E.plot_model_comparison(comp, ranked_all, fig_dir, pos_rate, sub, sup_set)
    if best_name:
        cm = comp.set_index("model").loc[best_name]
        E.plot_confusion({c: int(cm[f"oof_{c}"]) for c in E.CM_KEYS}, best_name, fig_dir,
                         sub + "\nCandidate best model under internal validation (selection rule in report).")
    E.plot_calibration(oof, list(ranked.model) + [m for m in ranked_all_nb.model if m in sup_set], fig_dir, sub,
                       supplementary=sup_set)
    LOG.info("Figures written to %s", fig_dir)

    # ---------------------------------------------------------------- supplementary repeated nested CV
    repeated = None
    if args.n_repeats >= 2:
        from .repeated_cv import run_repeated_cv
        repeated = run_repeated_cv(X, y, row_id, specs, models, args.seed, args.n_repeats, args.n_jobs, res,
                                   out, fig_dir, best_name, LOG, sub)

    # ---------------------------------------------------------------- metadata
    sha_after = D.sha256_file(data_path)
    if sha_after != sha_before:
        raise RuntimeError("Raw data file changed during the run")
    model_meta = {}
    for m in models:
        est = full[m]["estimator"]
        desc = describe_pipeline(est)
        model_meta[m] = {
            "role": model_role(m),
            **desc,
            "full_model_path": full_paths[m].as_posix(),
            "fold_model_paths": {str(k): v.as_posix() for k, v in fold_paths[m].items()},
            "full_refit_params": full[m]["best_params"],
            "rank_by_rule": rank_map.get(m),
            "rank_all_non_baseline_descriptive": rank_all_map.get(m),
        }
    metadata = {
        "task": "AKI binary classification (anonymous features X_1..X_46); internal validation only",
        "features_in_order": D.FEATURES,
        "binary_features": D.BINARY_FEATURES,
        "numeric_features": D.NUMERIC_FEATURES,
        "target": D.TARGET,
        "positive_class": D.POSITIVE_CLASS,
        "class_order_in_predict_proba": "use list(model.classes_).index(1) for the positive column",
        "threshold": E.THRESHOLD,
        "decision_rule": "y_pred = 1 if P(y=1|x) >= 0.5 else 0",
        "candidate_best_model": best_name,
        "candidate_best_model_note": ("Ranked first by outer 5-fold mean AUROC (tie-break AP, then Brier) among "
                                      "the 6 pre-specified formal models under internal nested CV; selected on the "
                                      "same outer results, so its score is not an independent test estimate. "
                                      "Supplementary models (LDA, KNN, ExtraTrees) were added post hoc and are "
                                      "never eligible."),
        "model_roles": {m: model_role(m) for m in models},
        "best_model_path": best_path.as_posix() if best_name else None,
        "best_model_is_copy_of": full_paths[best_name].as_posix() if best_name else None,
        "pipeline_step_names": {"preprocess": "ColumnTransformer (binary: mode imputer, kept 0/1; numeric: "
                                              "median imputer [+ StandardScaler for LR/ElasticNet_LR/SVM/LDA/KNN])",
                                "model": "classifier"},
        "transformed_feature_order": D.FEATURES,
        "preprocessing_note": ("All preprocessing is inside the saved Pipeline: pass raw X_1..X_46 columns as a "
                               "pandas DataFrame and do NOT standardise again. Imputers are defensive only "
                               "(the data contain no missing values); they were fitted on training data only."),
        "full_model_note": ("Full-data models were tuned and fitted on all 256 samples for hand-over; their outputs "
                            "on these samples are in-sample, NOT out-of-fold predictions. For out-of-sample "
                            "analysis use models/folds/<model>_fold_<k>.joblib on rows with splits.csv outer_fold == k."),
        "fold_model_note": "models/folds/<model>_fold_<k>.joblib was fitted on rows with outer_fold != k only.",
        "models": model_meta,
        "reload_checks": reload_checks,
        "reload_checks_all_identical": all_ok,
        "security_note": "joblib files execute code on load: only load files from this trusted project.",
        "data_sha256": sha_before,
        "package_versions": package_versions(),
        "mode": mode,
    }
    write_json(metadata, out / "model_metadata.json")

    (out / "environment.txt").write_text(environment_text(), encoding="utf-8")

    elapsed = round(time.time() - t_start, 1)
    run_config = {
        "mode": mode,
        "started": started,
        "elapsed_seconds": elapsed,
        "command": " ".join([Path(sys.executable).name, "-m", "src.train"] + (argv or sys.argv[1:])),
        "seed": args.seed,
        "n_jobs": args.n_jobs,
        "data": {"path": data_path.as_posix(), "sheet": args.sheet, "sha256_before": sha_before,
                 "sha256_after": sha_after, "unchanged": sha_before == sha_after},
        "features": D.FEATURES,
        "target": D.TARGET,
        "positive_class": 1,
        "outer_cv": {"type": "StratifiedKFold", "n_splits": N_OUTER, "shuffle": True, "random_state": args.seed,
                     "fold_val_sizes": [int(len(va)) for _, va in splits], "fold_details": fold_details,
                     "file": "splits.csv"},
        "inner_cv": {"type": "StratifiedKFold", "n_splits": N_INNER, "shuffle": True,
                     "random_state_rule": "seed + outer_fold (outer_fold 1..5); full-data refit uses seed + 0",
                     "shared_by_all_models_within_outer_fold": True, "full_refit_details": full_refit_details,
                     "file": "inner_splits.csv"},
        "tuning_metric": "roc_auc computed from predict_proba[:, classes_.index(1)] (custom scorer auc_proba_scorer)",
        "refit": "best inner parameters refitted on the complete outer-training set",
        "models": {m: {"role": model_role(m),
                       "search": specs[m].search,
                       "param_space": specs[m].param_space,
                       "grid_size": specs[m].grid_size() if specs[m].param_space else 1,
                       "n_candidates_evaluated": specs[m].n_candidates(),
                       "n_iter": specs[m].n_iter,
                       "random_search_random_state": args.seed if specs[m].search == "random" else None,
                       "inner_fits_per_outer_fold": specs[m].n_candidates() * N_INNER
                       if specs[m].search != "none" else 0,
                       "estimator": repr(specs[m].build(args.seed).named_steps[MODEL_STEP])}
                   for m in models},
        "threshold": E.THRESHOLD,
        "threshold_tuning": "none (fixed 0.5; outer labels never used for any choice)",
        "metrics": {m: E.METRIC_LABELS[m] for m in E.METRICS},
        "ap_definition": "sklearn.metrics.average_precision_score (step-wise Average Precision)",
        "zero_division_rule": "0.0 when denominator is 0; events recorded in warnings_and_diagnostics.json",
        "aggregation": {"cv_mean/cv_std": "mean and sample SD (ddof=1) over the 5 outer folds",
                        "oof": "metric computed once on the pooled 256 out-of-fold predictions"},
        "selection_rule": ("Among the 6 pre-specified formal models (Dummy and supplementary models excluded): "
                           "highest outer 5-fold mean AUROC; ties broken by higher mean AP, then lower mean Brier"),
        "supplementary_models": {
            "models": supplementary,
            "status": ("added post hoc, after the primary results of the 6 pre-specified models (and their repeated "
                       "nested CV) had been seen; search spaces fixed before their first run"),
            "evaluation": "identical nested CV, repeated nested CV, full refit and saving as the formal models",
            "selection": "never eligible as candidate best model; ranks among all non-baseline models are descriptive",
        },
        "resampling": "none (no SMOTE / no outlier removal / no global feature selection or scaling)",
        "package_versions": package_versions(),
    }
    if repeated is not None:
        run_config["repeated_cv"] = {
            "purpose": "supplementary stability check of performance and ranking; does not change the candidate",
            "n_repeats": repeated["n_repeats"],
            "repeat_seed_rule": "repeat_seed = seed + 1000 * r (r = 0..n_repeats-1); repeat 0 = primary run (reused)",
            "repeat_seeds": repeated["seeds"],
            "per_repeat_procedure": ("identical 5 x 3 nested CV with repeat_seed in place of seed: outer split, "
                                     "inner splits (repeat_seed + outer_fold), RandomizedSearchCV sampling and "
                                     "estimator random_state"),
            "aggregation": ("metrics computed within each repeat (5-fold mean; pooled 256 OOF), then mean / SD "
                            "(ddof=1) / min / max across repeats"),
            "not_done": ("no pooling of the n_repeats x 256 predictions as independent samples; no confidence "
                         "intervals from repeats or folds; no re-selection of the candidate best model"),
            "models_saved": "none (hand-over models come from the primary run)",
            "elapsed_seconds": repeated["elapsed_seconds"],
            "dir": "repeated_cv/",
        }
    write_json(run_config, out / "run_config.json")

    from .report import write_report
    write_report(out, summary, run_config, comp, fold_metrics, paired_df, best_name, best_params,
                 json.loads((out / "warnings_and_diagnostics.json").read_text(encoding="utf-8")), metadata,
                 repeated)
    LOG.info("Done in %.1f s. Candidate best model: %s", time.time() - t_start, best_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
