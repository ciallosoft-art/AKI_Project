"""Pipelines, estimators and hyper-parameter search spaces.

Every model is an sklearn Pipeline with two named steps:
    "preprocess" -> ColumnTransformer (fitted only on the data passed to fit)
    "model"      -> the classifier
Linear models / SVM / LDA / KNN: binary columns kept as 0/1 (mode imputer, defensive
only), numeric columns median-imputed (defensive only) + StandardScaler.
Tree models / Dummy: same imputers, no scaling.

Roles:
    baseline      -> Dummy (reference only)
    formal        -> the 6 pre-specified models of TASK.md; the candidate best model is
                     chosen among these only
    supplementary -> LDA, KNN, ExtraTrees, added AFTER the primary results of the formal
                     models had been seen (post hoc comparison models). Their search spaces
                     were fixed before they were first run; they are evaluated identically
                     but are never eligible as candidate best model.
The transformed feature order equals the natural order X_1 .. X_46.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .data import BINARY_FEATURES, NUMERIC_FEATURES

PREPROCESS_STEP = "preprocess"
MODEL_STEP = "model"
MODEL_ORDER = ["Dummy", "LR", "ElasticNet_LR", "SVM", "RF", "GBDT", "XGBoost", "LDA", "KNN", "ExtraTrees"]
BASELINE_MODELS = {"Dummy"}
SUPPLEMENTARY_MODELS = {"LDA", "KNN", "ExtraTrees"}
# Rough relative fitting cost, used only to schedule slow jobs first (no effect on results).
FIT_COST = {"RF": 0, "ExtraTrees": 1, "XGBoost": 2, "GBDT": 3, "SVM": 4, "KNN": 5, "ElasticNet_LR": 6,
            "LR": 7, "LDA": 8, "Dummy": 9}


def model_role(name: str) -> str:
    if name in BASELINE_MODELS:
        return "baseline"
    if name in SUPPLEMENTARY_MODELS:
        return "supplementary"
    return "formal"

# Full-run search budgets (RandomizedSearchCV n_iter).
RANDOM_SEARCH_N_ITER = 20


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("binary", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


@dataclass
class ModelSpec:
    name: str
    role: str
    scale_numeric: bool
    search: str  # "none" | "grid" | "random"
    param_space: dict = field(default_factory=dict)
    n_iter: int | None = None

    def build(self, seed: int) -> Pipeline:
        return Pipeline([
            (PREPROCESS_STEP, make_preprocessor(self.scale_numeric)),
            (MODEL_STEP, _make_estimator(self.name, seed)),
        ])

    def n_candidates(self) -> int:
        full = 1
        for v in self.param_space.values():
            full *= len(v)
        if self.search == "random":
            return min(self.n_iter, full)
        return full if self.param_space else 1

    def grid_size(self) -> int:
        full = 1
        for v in self.param_space.values():
            full *= len(v)
        return full


def _make_estimator(name: str, seed: int):
    if name == "Dummy":
        return DummyClassifier(strategy="prior")
    if name == "LR":
        return LogisticRegression(penalty="l2", solver="lbfgs", max_iter=5000, random_state=seed)
    if name == "ElasticNet_LR":
        # max_iter raised from 5000 to 20000 after the smoke test showed saga hitting the
        # iteration limit in 2 inner fits (numerical convergence only; not performance-driven).
        return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5,
                                  max_iter=20000, random_state=seed)
    if name == "SVM":
        return SVC(kernel="rbf", probability=True, random_state=seed)
    if name == "RF":
        return RandomForestClassifier(random_state=seed, n_jobs=1)
    if name == "GBDT":
        return GradientBoostingClassifier(random_state=seed)
    if name == "LDA":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "KNN":
        return KNeighborsClassifier()
    if name == "ExtraTrees":
        return ExtraTreesClassifier(random_state=seed, n_jobs=1)
    if name == "XGBoost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )
    raise KeyError(name)


def _p(space: dict) -> dict:
    """Prefix parameter names with the pipeline step name."""
    return {f"{MODEL_STEP}__{k}": v for k, v in space.items()}


def get_model_specs(smoke: bool = False) -> dict[str, ModelSpec]:
    """Return the model specifications.

    `smoke=True` returns reduced spaces for the tree ensembles (linear models
    and SVM keep their full grids so convergence can be checked); smoke runs
    are only for pipeline checking and are never reported as results.
    """
    specs = {
        "Dummy": ModelSpec("Dummy", "baseline", False, "none"),
        "LR": ModelSpec("LR", "formal", True, "grid", _p({
            "C": [0.01, 0.1, 1, 10],
            "class_weight": [None, "balanced"],
        })),
        "ElasticNet_LR": ModelSpec("ElasticNet_LR", "formal", True, "grid", _p({
            "C": [0.01, 0.1, 1, 10],
            "l1_ratio": [0.2, 0.5, 0.8],
            "class_weight": [None, "balanced"],
        })),
        "SVM": ModelSpec("SVM", "formal", True, "grid", _p({
            "C": [0.1, 1, 10],
            "gamma": ["scale", 0.01, 0.1],
            "class_weight": [None, "balanced"],
        })),
        "RF": ModelSpec("RF", "formal", False, "random", _p({
            "n_estimators": [200, 400],
            "max_depth": [3, 5, None],
            "min_samples_leaf": [2, 5, 10],
            "max_features": ["sqrt", 0.5],
            "class_weight": [None, "balanced"],
        }), n_iter=RANDOM_SEARCH_N_ITER),
        "GBDT": ModelSpec("GBDT", "formal", False, "random", _p({
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.03, 0.1],
            "max_depth": [1, 2, 3],
            "min_samples_leaf": [5, 10],
        }), n_iter=RANDOM_SEARCH_N_ITER),
        "XGBoost": ModelSpec("XGBoost", "formal", False, "random", _p({
            "n_estimators": [50, 100, 200],
            "max_depth": [2, 3],
            "learning_rate": [0.03, 0.1],
            "min_child_weight": [1, 5],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "reg_lambda": [1, 5],
        }), n_iter=RANDOM_SEARCH_N_ITER),
        # ---- supplementary (post hoc) comparison models; spaces fixed before first run
        "LDA": ModelSpec("LDA", "supplementary", True, "grid", _p({
            "shrinkage": ["auto", 0.01, 0.1, 0.3, 0.5, 0.7, 0.9],
        })),
        "KNN": ModelSpec("KNN", "supplementary", True, "grid", _p({
            "n_neighbors": [5, 9, 15, 21, 31],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        })),
        "ExtraTrees": ModelSpec("ExtraTrees", "supplementary", False, "random", _p({
            "n_estimators": [200, 400],
            "max_depth": [3, 5, None],
            "min_samples_leaf": [2, 5, 10],
            "max_features": ["sqrt", 0.5],
            "class_weight": [None, "balanced"],
        }), n_iter=RANDOM_SEARCH_N_ITER),
    }
    if smoke:
        specs["ExtraTrees"].param_space = _p({"n_estimators": [50], "max_depth": [3, None],
                                              "min_samples_leaf": [5], "max_features": ["sqrt"],
                                              "class_weight": [None, "balanced"]})
        specs["ExtraTrees"].n_iter = 2
        specs["RF"].param_space = _p({"n_estimators": [50], "max_depth": [3, None],
                                      "min_samples_leaf": [5], "max_features": ["sqrt"],
                                      "class_weight": [None, "balanced"]})
        specs["RF"].n_iter = 2
        specs["GBDT"].param_space = _p({"n_estimators": [50], "learning_rate": [0.1],
                                        "max_depth": [1, 2], "min_samples_leaf": [5]})
        specs["GBDT"].n_iter = 2
        specs["XGBoost"].param_space = _p({"n_estimators": [50], "max_depth": [2, 3],
                                           "learning_rate": [0.1], "min_child_weight": [1],
                                           "subsample": [1.0], "colsample_bytree": [1.0],
                                           "reg_lambda": [1]})
        specs["XGBoost"].n_iter = 2
    return specs


def describe_pipeline(pipe: Pipeline) -> dict:
    """Step names, estimator classes and transformed feature order (no fitted values)."""
    pre = pipe.named_steps[PREPROCESS_STEP]
    num_steps = [name for name, _ in pre.transformers[1][1].steps]
    try:
        out_features = [str(f) for f in pre.get_feature_names_out()]
    except Exception:  # not fitted
        out_features = None
    est = pipe.named_steps[MODEL_STEP]
    return {
        "pipeline_steps": [name for name, _ in pipe.steps],
        "preprocess_class": f"{type(pre).__module__}.{type(pre).__name__}",
        "preprocess_transformers": {
            "binary": {"columns": BINARY_FEATURES, "steps": ["SimpleImputer(most_frequent)"]},
            "numeric": {"columns": NUMERIC_FEATURES, "steps": num_steps},
        },
        "transformed_feature_order": out_features,
        "estimator_class": f"{type(est).__module__}.{type(est).__name__}",
        "classes_": [int(c) for c in getattr(est, "classes_", [])],
    }
