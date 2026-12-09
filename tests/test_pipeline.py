"""Tests for data validation, splitting, leakage safety, metrics and saved artefacts.

Artefact tests (section 3) check the formal run in `outputs/` and are skipped if it
has not been produced yet. Run: python -m pytest tests -q
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score)

from src import data as D
from src import evaluate as E
from src.models import MODEL_ORDER, get_model_specs
from src.train import inner_seed_for, inner_splits, main, outer_splits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "aki.xlsx"
OUT = ROOT / "outputs"


@pytest.fixture(scope="module")
def df():
    return D.load_raw(DATA)


@pytest.fixture(scope="module")
def xy(df):
    return D.get_xy(df)


# ============================================================ 1. data & splits

def test_data_validation_matches_task(df):
    s = D.validate(df)
    assert s["matches_expected"], s["differences_from_expected"]
    assert s["n_rows"] == 256 and s["label_counts"] == {"0": 174, "1": 82}
    assert s["n_missing_total"] == 0 and s["n_duplicate_rows_features_and_label"] == 0
    assert s["constant_features"] == []


def test_feature_matrix_shape_and_columns(xy):
    X, y, row_id = xy
    assert X.shape == (256, 46)
    assert list(X.columns) == [f"X_{i}" for i in range(1, 47)]
    assert "y" not in X.columns and "row_id" not in X.columns
    assert set(np.unique(y)) == {0, 1}
    assert (row_id == np.arange(256)).all()


def test_validation_rejects_bad_structure(df):
    bad = df.copy()
    bad.loc[0, "y"] = 2
    with pytest.raises(D.DataValidationError):
        D.validate(bad)
    bad = df.copy()
    bad.loc[0, "X_3"] = 5
    with pytest.raises(D.DataValidationError):
        D.validate(bad)
    with pytest.raises(D.DataValidationError):
        D.validate(df.drop(columns=["X_10"]))


def test_outer_splits_disjoint_complete_reproducible(xy):
    _, y, _ = xy
    s1, s2 = outer_splits(y, 42), outer_splits(y, 42)
    counts = np.zeros(len(y), dtype=int)
    for (tr, va), (tr2, va2) in zip(s1, s2):
        assert len(np.intersect1d(tr, va)) == 0
        assert len(tr) + len(va) == len(y)
        assert np.array_equal(va, va2) and np.array_equal(tr, tr2)
        assert 204 <= len(tr) <= 205 and 51 <= len(va) <= 52
        assert 16 <= y[va].sum() <= 17  # stratified
        counts[va] += 1
    assert (counts == 1).all()


def test_inner_splits_stay_inside_outer_training(xy):
    _, y, _ = xy
    for k, (tr, va) in enumerate(outer_splits(y, 42), start=1):
        cv = inner_splits(y[tr], inner_seed_for(42, k))
        seen = np.zeros(len(tr), dtype=int)
        for itr, iva in cv:
            assert max(itr.max(), iva.max()) < len(tr)  # relative to the outer-training subset
            assert len(np.intersect1d(tr[iva], va)) == 0 and len(np.intersect1d(tr[itr], va)) == 0
            seen[iva] += 1
        assert (seen == 1).all()


# ============================================================ 2. pipelines & metrics

def test_scaler_fitted_on_training_rows_only(xy):
    X, y, _ = xy
    tr, va = outer_splits(y, 42)[0]
    pipe = get_model_specs()["LR"].build(42).fit(X.iloc[tr], y[tr])
    scaler = pipe.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scaler"]
    assert np.allclose(scaler.mean_, X.iloc[tr][D.NUMERIC_FEATURES].mean().to_numpy())
    assert not np.allclose(scaler.mean_, X[D.NUMERIC_FEATURES].mean().to_numpy())
    out_names = list(pipe.named_steps["preprocess"].get_feature_names_out())
    assert out_names == D.FEATURES


@pytest.mark.parametrize("name", MODEL_ORDER)
def test_every_model_fits_and_outputs_probabilities(xy, name):
    X, y, _ = xy
    tr, va = outer_splits(y, 42)[0]
    pipe = get_model_specs()[name].build(42).fit(X.iloc[tr], y[tr])
    assert list(pipe.classes_) == [0, 1]
    p = E.predict_positive_proba(pipe, X.iloc[va])
    assert p.shape == (len(va),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_compute_metrics_agrees_with_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 200), 0, 1)
    m = E.compute_metrics(y, p)
    yp = (p >= 0.5).astype(int)
    assert m["auroc"] == pytest.approx(roc_auc_score(y, p))
    assert m["ap"] == pytest.approx(average_precision_score(y, p))
    assert m["accuracy"] == pytest.approx(accuracy_score(y, yp))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, yp))
    assert m["precision"] == pytest.approx(precision_score(y, yp))
    assert m["recall"] == pytest.approx(recall_score(y, yp))
    assert m["specificity"] == pytest.approx(recall_score(y, yp, pos_label=0))
    assert m["f1"] == pytest.approx(f1_score(y, yp))
    assert m["brier"] == pytest.approx(brier_score_loss(y, p))
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == 200


def test_zero_division_is_flagged():
    m = E.compute_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4]))
    assert m["precision"] == 0.0 and "precision" in m["zero_division"]
    assert m["tp"] == 0 and m["fn"] == 2


def test_threshold_is_inclusive():
    m = E.compute_metrics(np.array([0, 1]), np.array([0.2, 0.5]))
    assert m["tp"] == 1


def test_smoke_run_end_to_end(tmp_path):
    """Tiny end-to-end run (2 models) into a temp dir; checks artefact integrity only."""
    out = tmp_path / "smoke"
    assert main(["--data", str(DATA), "--output", str(out), "--smoke", "--models", "Dummy", "LR",
                 "--n-jobs", "2", "--n-repeats", "2"]) == 0
    oof = pd.read_csv(out / "oof_predictions.csv")
    assert oof.groupby("model").size().to_dict() == {"Dummy": 256, "LR": 256}
    assert json.loads((out / "run_config.json").read_text(encoding="utf-8"))["mode"] == "smoke"
    assert (out / "models" / "best_model.joblib").exists()
    assert "SMOKE TEST" in (out / "training_report.md").read_text(encoding="utf-8")
    rep = pd.read_csv(out / "repeated_cv" / "repeated_oof_predictions.csv")
    assert rep.groupby(["repeat", "model"]).size().eq(256).all() and set(rep.repeat) == {0, 1}


def test_no_interpretability_code():
    pattern = re.compile(r"\b(shap|lime|permutation_importance|feature_importances_|coef_)\b")
    for f in (ROOT / "src").glob("*.py"):
        hits = [ln for ln in f.read_text(encoding="utf-8").splitlines()
                if pattern.search(ln) and not ln.lstrip().startswith("#")]
        assert not hits, (f.name, hits)
    req_lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower().splitlines()
    packages = [ln.split("==")[0].strip() for ln in req_lines if ln.strip() and not ln.startswith("#")]
    for pkg in ("shap", "lime", "torch", "tensorflow", "keras"):
        assert pkg not in packages


# ============================================================ 3. formal-run artefacts

needs_outputs = pytest.mark.skipif(not (OUT / "run_config.json").exists(), reason="formal run not produced yet")


@pytest.fixture(scope="module")
def run_cfg():
    return json.loads((OUT / "run_config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def oof():
    return pd.read_csv(OUT / "oof_predictions.csv")


@needs_outputs
def test_formal_run_mode_and_data_unchanged(run_cfg):
    assert run_cfg["mode"] == "full"
    assert run_cfg["data"]["unchanged"]
    assert run_cfg["data"]["sha256_before"] == D.sha256_file(DATA)


@needs_outputs
def test_saved_splits_match_recomputed(xy, run_cfg):
    _, y, row_id = xy
    s = pd.read_csv(OUT / "splits.csv")
    assert list(s.columns) == ["row_id", "outer_fold"]
    assert len(s) == 256 and s.row_id.is_unique and (s.row_id.to_numpy() == row_id).all()
    for k, (tr, va) in enumerate(outer_splits(y, run_cfg["seed"]), start=1):
        assert set(s.row_id[s.outer_fold == k]) == set(va)
    inner = pd.read_csv(OUT / "inner_splits.csv")
    for k in range(1, 6):
        rows = inner[inner.stage == f"outer_fold_{k}"].row_id
        assert rows.is_unique and set(rows) == set(s.row_id[s.outer_fold != k])


@needs_outputs
def test_oof_predictions_integrity(oof, xy):
    _, y, _ = xy
    s = pd.read_csv(OUT / "splits.csv")
    assert list(oof.columns) == ["row_id", "outer_fold", "model", "y_true", "y_prob", "y_pred"]
    for m, d in oof.groupby("model"):
        d = d.sort_values("row_id")
        assert len(d) == 256 and d.row_id.is_unique and set(d.row_id) == set(range(256)), m
        assert not d.isna().any().any(), m
        assert d.y_prob.between(0, 1).all(), m
        assert (d.y_pred.to_numpy() == (d.y_prob.to_numpy() >= 0.5).astype(int)).all(), m
        assert (d.y_true.to_numpy() == y).all(), m
        assert (d.outer_fold.to_numpy() == s.outer_fold.to_numpy()).all(), m


@needs_outputs
def test_metrics_files_recompute_from_oof(oof):
    fm = pd.read_csv(OUT / "fold_metrics.csv")
    comp = pd.read_csv(OUT / "model_comparison.csv")
    for (m, k), d in oof.groupby(["model", "outer_fold"]):
        row = fm[(fm.model == m) & (fm.outer_fold == k)].iloc[0]
        ref = E.compute_metrics(d.y_true, d.y_prob)
        assert row.tn + row.fp + row.fn + row.tp == len(d) == row.n_val
        for met in E.METRICS + E.CM_KEYS:
            assert row[met] == pytest.approx(ref[met], abs=1e-12), (m, k, met)
    for m, d in oof.groupby("model"):
        c = comp[comp.model == m].iloc[0]
        ref = E.compute_metrics(d.y_true, d.y_prob)
        f = fm[fm.model == m]
        assert c.oof_tn + c.oof_fp + c.oof_fn + c.oof_tp == 256
        for met in E.METRICS:
            assert c[f"{met}_oof"] == pytest.approx(ref[met], abs=1e-12)
            assert c[f"{met}_cv_mean"] == pytest.approx(f[met].mean(), abs=1e-12)
            assert c[f"{met}_cv_std"] == pytest.approx(f[met].std(ddof=1), abs=1e-12)


@needs_outputs
def test_best_model_follows_selection_rule():
    comp = pd.read_csv(OUT / "model_comparison.csv")
    meta = json.loads((OUT / "model_metadata.json").read_text(encoding="utf-8"))
    formal = comp[comp.role == "formal"].sort_values(["auroc_cv_mean", "ap_cv_mean", "brier_cv_mean"],
                                                     ascending=[False, False, True])
    assert meta["candidate_best_model"] == formal.model.iloc[0]
    assert comp.loc[comp.is_candidate_best, "model"].tolist() == [formal.model.iloc[0]]
    # the 6 pre-specified models are the only candidates; supplementary models are never eligible
    assert sorted(formal.model) == sorted(["LR", "ElasticNet_LR", "SVM", "RF", "GBDT", "XGBoost"])
    roles = dict(zip(comp.model, comp.role))
    assert {m for m, r in roles.items() if r == "supplementary"} == {"LDA", "KNN", "ExtraTrees"}
    assert roles["Dummy"] == "baseline"
    assert comp.loc[comp.role != "formal", "rank_by_rule"].isna().all()
    nb = comp[comp.role != "baseline"].sort_values(["auroc_cv_mean", "ap_cv_mean", "brier_cv_mean"],
                                                   ascending=[False, False, True])
    assert nb.rank_all_non_baseline_descriptive.tolist() == list(range(1, len(nb) + 1))


@needs_outputs
def test_fold_models_reproduce_oof_predictions(oof, xy):
    """Each saved fold Pipeline reproduces its OOF probabilities on its own validation rows."""
    X, _, _ = xy
    s = pd.read_csv(OUT / "splits.csv")
    for m in oof.model.unique():
        for k in range(1, 6):
            model = joblib.load(OUT / "models" / "folds" / f"{m}_fold_{k}.joblib")
            rows = s.row_id[s.outer_fold == k].to_numpy()
            expect = oof[(oof.model == m) & (oof.outer_fold == k)].sort_values("row_id").y_prob.to_numpy()
            got = E.predict_positive_proba(model, X.iloc[rows])
            assert np.allclose(got, expect, rtol=0, atol=1e-12), (m, k)


@needs_outputs
def test_full_and_best_models_load_and_predict(xy):
    X, _, _ = xy
    meta = json.loads((OUT / "model_metadata.json").read_text(encoding="utf-8"))
    for m, info in meta["models"].items():
        model = joblib.load(ROOT / info["full_model_path"]) if not Path(info["full_model_path"]).is_absolute() \
            else joblib.load(info["full_model_path"])
        p = E.predict_positive_proba(model, X)
        assert p.shape == (256,) and ((p >= 0) & (p <= 1)).all(), m
        assert info["pipeline_steps"] == ["preprocess", "model"]
        assert info["transformed_feature_order"] == D.FEATURES
    best = joblib.load(OUT / "models" / "best_model.joblib")
    same = joblib.load(OUT / "models" / f"{meta['candidate_best_model']}.joblib")
    assert np.array_equal(best.predict_proba(X), same.predict_proba(X))
    assert meta["reload_checks_all_identical"]


@needs_outputs
def test_required_deliverables_exist():
    for f in ["data_summary.json", "run_config.json", "environment.txt", "splits.csv", "fold_metrics.csv",
              "model_comparison.csv", "oof_predictions.csv", "best_params.json", "model_metadata.json",
              "training_report.md"]:
        assert (OUT / f).stat().st_size > 0, f
    for f in ["roc_curves", "pr_curves", "model_comparison", "confusion_matrix_best", "calibration_curves"]:
        assert (OUT / "figures" / f"{f}.png").exists(), f
    bp = json.loads((OUT / "best_params.json").read_text(encoding="utf-8"))
    for m, v in bp.items():
        assert set(v["outer_folds"]) == {"1", "2", "3", "4", "5"} and "full_refit" in v


# ============================================================ 4. supplementary repeated nested CV

needs_repeated = pytest.mark.skipif(not (OUT / "repeated_cv" / "repeated_summary.csv").exists(),
                                    reason="repeated CV not produced yet")
RDIR = OUT / "repeated_cv"


@needs_repeated
def test_repeated_splits_valid_and_repeat0_is_primary(xy, run_cfg):
    _, y, _ = xy
    rs = pd.read_csv(RDIR / "repeated_splits.csv")
    primary = pd.read_csv(OUT / "splits.csv")
    cfg = run_cfg["repeated_cv"]
    assert sorted(rs.repeat.unique()) == list(range(cfg["n_repeats"]))
    for r, d in rs.groupby("repeat"):
        d = d.sort_values("row_id")
        assert len(d) == 256 and d.row_id.is_unique and set(d.outer_fold) == {1, 2, 3, 4, 5}
        assert d.repeat_seed.iloc[0] == run_cfg["seed"] + 1000 * r
        for k, (tr, va) in enumerate(outer_splits(y, int(d.repeat_seed.iloc[0])), start=1):
            assert set(d.row_id[d.outer_fold == k]) == set(va)
            assert 16 <= y[va].sum() <= 17
    r0 = rs[rs.repeat == 0].sort_values("row_id").outer_fold.to_numpy()
    assert (r0 == primary.outer_fold.to_numpy()).all()
    folds = rs.pivot(index="row_id", columns="repeat", values="outer_fold")
    assert folds.T.drop_duplicates().shape[0] == cfg["n_repeats"]  # every repeat is a different partition


@needs_repeated
def test_repeated_oof_integrity_and_repeat0_equals_primary(oof):
    rep = pd.read_csv(RDIR / "repeated_oof_predictions.csv")
    rs = pd.read_csv(RDIR / "repeated_splits.csv")
    for (r, m), d in rep.groupby(["repeat", "model"]):
        d = d.sort_values("row_id")
        assert len(d) == 256 and d.row_id.is_unique and not d.isna().any().any(), (r, m)
        assert d.y_prob.between(0, 1).all()
        assert (d.y_pred.to_numpy() == (d.y_prob.to_numpy() >= 0.5).astype(int)).all()
        folds = rs[rs.repeat == r].sort_values("row_id").outer_fold.to_numpy()
        assert (d.outer_fold.to_numpy() == folds).all()
    r0 = rep[rep.repeat == 0].drop(columns="repeat").sort_values(["model", "row_id"]).reset_index(drop=True)
    pr = oof.sort_values(["model", "row_id"]).reset_index(drop=True)[r0.columns]
    pd.testing.assert_frame_equal(r0, pr)


@needs_repeated
def test_repeated_metrics_recompute():
    rep = pd.read_csv(RDIR / "repeated_oof_predictions.csv")
    fm = pd.read_csv(RDIR / "repeated_fold_metrics.csv")
    rm = pd.read_csv(RDIR / "repeated_repeat_metrics.csv")
    sm = pd.read_csv(RDIR / "repeated_summary.csv")
    for (r, m, k), d in rep.groupby(["repeat", "model", "outer_fold"]):
        row = fm[(fm.repeat == r) & (fm.model == m) & (fm.outer_fold == k)].iloc[0]
        ref = E.compute_metrics(d.y_true, d.y_prob)
        for met in E.METRICS + E.CM_KEYS:
            assert row[met] == pytest.approx(ref[met], abs=1e-12)
    for (r, m), d in rep.groupby(["repeat", "model"]):
        row = rm[(rm.repeat == r) & (rm.model == m)].iloc[0]
        ref = E.compute_metrics(d.y_true, d.y_prob)
        f = fm[(fm.repeat == r) & (fm.model == m)]
        for met in E.METRICS:
            assert row[f"{met}_oof"] == pytest.approx(ref[met], abs=1e-12)
            assert row[f"{met}_cv_mean"] == pytest.approx(f[met].mean(), abs=1e-12)
    for m, d in rm.groupby("model"):
        row = sm[sm.model == m].iloc[0]
        assert row.n_repeats == d.repeat.nunique()
        for met in E.METRICS:
            assert row[f"{met}_repeat_mean"] == pytest.approx(d[f"{met}_cv_mean"].mean(), abs=1e-12)
            assert row[f"{met}_repeat_sd"] == pytest.approx(d[f"{met}_cv_mean"].std(ddof=1), abs=1e-12)
    # ranks inside each repeat follow the pre-specified rule
    for r, d in rm[rm.role == "formal"].groupby("repeat"):
        order = d.sort_values(["auroc_cv_mean", "ap_cv_mean", "brier_cv_mean"],
                              ascending=[False, False, True]).model.tolist()
        assert d.set_index("model").loc[order, "rank_in_repeat"].tolist() == list(range(1, len(order) + 1))
    rc = pd.read_csv(RDIR / "repeated_rank_counts.csv", index_col="model")
    assert (rc.sum(axis=1) == rm.repeat.nunique()).all()
    assert set(rc.index) == set(rm.loc[rm.role == "formal", "model"])
    for r, d in rm[rm.role != "baseline"].groupby("repeat"):
        order = d.sort_values(["auroc_cv_mean", "ap_cv_mean", "brier_cv_mean"],
                              ascending=[False, False, True]).model.tolist()
        assert (d.set_index("model").loc[order, "rank_in_repeat_all_descriptive"].tolist()
                == list(range(1, len(order) + 1)))
    assert rm.loc[rm.role != "formal", "rank_in_repeat"].isna().all()


@needs_repeated
def test_repeated_primary_repeat_matches_primary_metrics():
    rm = pd.read_csv(RDIR / "repeated_repeat_metrics.csv")
    comp = pd.read_csv(OUT / "model_comparison.csv")
    r0 = rm[rm.repeat == 0].set_index("model")
    for _, c in comp.iterrows():
        for met in E.METRICS:
            assert r0.loc[c.model, f"{met}_cv_mean"] == pytest.approx(c[f"{met}_cv_mean"], abs=1e-12)
            assert r0.loc[c.model, f"{met}_oof"] == pytest.approx(c[f"{met}_oof"], abs=1e-12)
    assert (OUT / "figures" / "repeated_cv_auroc.png").exists()
