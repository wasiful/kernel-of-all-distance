#!/usr/bin/env python3
"""Same repeated-holdout benchmark with the adaptive KoAD extension.

Reuses the original three scikit-learn datasets, 10 repeated stratified 75/25
splits (seed 42), original four baseline pipelines and adds direct IMQ-SVC and
Adaptive KoAD. All learned processing is fitted on each training fold only.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from pathlib import Path
from argparse import Namespace

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

import master_kernel_classifier as old_mk
from adaptive_kernel_of_all_distance import AdaptiveKernelOfAllDistanceClassifier

DATASETS = [
    ("Breast Cancer Wisconsin (Diagnostic)", __import__("sklearn.datasets", fromlist=["load_breast_cancer"]).load_breast_cancer,
     "569 samples; 30 numeric features; 2 classes"),
    ("Wine Recognition", __import__("sklearn.datasets", fromlist=["load_wine"]).load_wine,
     "178 samples; 13 numeric features; 3 classes"),
    ("Optical Handwritten Digits", __import__("sklearn.datasets", fromlist=["load_digits"]).load_digits,
     "1,797 samples; 64 pixel-intensity features; 10 classes"),
]
METHOD_ORDER = [
    "Linear SVM (flat baseline)",
    "Radial lift + Linear SVM",
    "Standard RBF SVM",
    "Direct IMQ SVM",
    "Original KoAD + Linear SVM",
    "Original KoAD + Linear SVM (C=0.01)",
    "Adaptive KoAD (learned a,b,c functions)",
]


class InverseMultiquadricSVC(ClassifierMixin, BaseEstimator):
    """SVC using the conventional fixed IMQ kernel, as a direct family control."""
    def __init__(self, C: float = 1.0, theta: float = 1.0):
        self.C = C
        self.theta = theta

    def fit(self, X, y):
        X = check_array(X, dtype=float)
        self.X_fit_ = X.copy()
        self.svc_ = SVC(C=self.C, kernel="precomputed")
        d2 = euclidean_distances(X, X, squared=True)
        gram = 1.0 / np.sqrt(np.maximum(d2, 0.0) + self.theta)
        self.svc_.fit(gram, y)
        self.classes_ = self.svc_.classes_
        return self

    def predict(self, X):
        check_is_fitted(self, ["X_fit_", "svc_"])
        X = check_array(X, dtype=float)
        d2 = euclidean_distances(X, self.X_fit_, squared=True)
        gram = 1.0 / np.sqrt(np.maximum(d2, 0.0) + self.theta)
        return self.svc_.predict(gram)


def make_adaptive_model(X_train: pd.DataFrame, cfg: Namespace, seed: int) -> Pipeline:
    return Pipeline([
        ("preprocess", old_mk.make_preprocessor(X_train)),
        ("scale", StandardScaler()),
        ("adaptive_koad", AdaptiveKernelOfAllDistanceClassifier(
            n_prototypes=cfg.prototypes,
            rank=cfg.rank,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            epsilon=cfg.epsilon,
            b_ratio=cfg.b_ratio,
            linear_C=cfg.linear_C,
            random_state=seed,
        )),
    ])


def make_imq_model(X_train: pd.DataFrame) -> Pipeline:
    return Pipeline([
        ("preprocess", old_mk.make_preprocessor(X_train)),
        ("scale", StandardScaler()),
        ("imq_svc", InverseMultiquadricSVC(C=1.0, theta=1.0)),
    ])


def make_all_models(X_train: pd.DataFrame, cfg: Namespace, seed: int) -> dict[str, Pipeline]:
    old_cfg = Namespace(
        C=1.0, seed=seed, prototypes=cfg.prototypes, a="auto", b=None,
        b_ratio=0.35, c=1.0, epsilon=0.05,
    )
    templates = old_mk.make_models(X_train, old_cfg)
    original_koad = templates["Master-Kernel distance + Linear SVM"]
    fair_readout_koad = clone(original_koad).set_params(classifier__C=0.01)
    models = {
        "Linear SVM (flat baseline)": templates["Linear SVM (flat baseline)"],
        "Radial lift + Linear SVM": templates["Radial lift + Linear SVM"],
        "Standard RBF SVM": templates["Standard RBF SVM"],
        "Direct IMQ SVM": make_imq_model(X_train),
        "Original KoAD + Linear SVM": original_koad,
        "Original KoAD + Linear SVM (C=0.01)": fair_readout_koad,
        "Adaptive KoAD (learned a,b,c functions)": make_adaptive_model(X_train, cfg, seed),
    }
    return models


def fresh(model: Pipeline, seed: int) -> Pipeline:
    from sklearn.base import clone
    out = clone(model)
    if "classifier" in out.named_steps:
        clf = out.named_steps["classifier"]
        if hasattr(clf, "random_state"):
            out.set_params(classifier__random_state=seed)
    if "master_kernel" in out.named_steps:
        out.set_params(master_kernel__random_state=seed)
    if "adaptive_koad" in out.named_steps:
        out.set_params(adaptive_koad__random_state=seed)
    return out


def run_benchmark(repeats: int, test_size: float, seed: int, outdir: Path,
                  cfg: Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_rows: list[dict] = []
    dataset_rows: list[dict] = []
    outdir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for ds_index, (ds_name, loader, description) in enumerate(DATASETS):
            ds = loader(as_frame=True)
            X, y = ds.data.copy(), np.asarray(ds.target)
            splitter = StratifiedShuffleSplit(n_splits=repeats, test_size=test_size, random_state=seed)
            splits = list(splitter.split(X, y))
            class_counts = pd.Series(y).value_counts().sort_index().to_dict()
            print(f"\n{ds_name}: n={len(y)}, p={X.shape[1]}, classes={len(np.unique(y))}, counts={class_counts}", flush=True)

            # Warm-up runs are not included in timing summaries.
            tr0, te0 = splits[0]
            for name, template in make_all_models(X.iloc[tr0], cfg, seed + ds_index).items():
                model = fresh(template, seed + ds_index)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X.iloc[tr0], y[tr0])
                    model.predict(X.iloc[te0])

            for rep, (train_idx, test_idx) in enumerate(splits, start=1):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                templates = make_all_models(X_train, cfg, seed + rep - 1 + ds_index * 1000)
                for name in METHOD_ORDER:
                    model = fresh(templates[name], seed + rep - 1 + ds_index * 1000)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=ConvergenceWarning)
                        warnings.simplefilter("ignore", category=UserWarning)
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        t0 = time.perf_counter()
                        model.fit(X_train, y_train)
                        fit_seconds = time.perf_counter() - t0
                        t1 = time.perf_counter()
                        pred = model.predict(X_test)
                        predict_seconds = time.perf_counter() - t1
                    raw_rows.append({
                        "Dataset": ds_name, "Repeat": rep, "Method": name,
                        "Accuracy": accuracy_score(y_test, pred),
                        "Balanced accuracy": balanced_accuracy_score(y_test, pred),
                        "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0),
                        "Fit time (s)": fit_seconds,
                        "Predict time (s)": predict_seconds,
                        "Total time (s)": fit_seconds + predict_seconds,
                    })
                    if name == "Adaptive KoAD (learned a,b,c functions)":
                        clf = model.named_steps["adaptive_koad"]
                        raw_rows[-1]["Adaptive training accuracy"] = clf.training_accuracy_
                        raw_rows[-1]["Final training loss"] = clf.training_loss_[-1]
                # Checkpoint raw measurements in case a long run is interrupted.
                pd.DataFrame(raw_rows).to_csv(outdir / "adaptive_koad_benchmark_checkpoint.csv", index=False)
                print(f"  split {rep}/{repeats} complete", flush=True)

            dataset_rows.append({
                "Dataset": ds_name, "Description": description, "Samples": len(y),
                "Features": X.shape[1], "Classes": len(np.unique(y)),
                "Class counts": json.dumps(class_counts), "Repeats": repeats,
                "Test fraction": test_size, "Split seed": seed,
            })

    raw = pd.DataFrame(raw_rows)
    agg_rows = []
    metrics = ["Accuracy", "Balanced accuracy", "Macro F1", "Fit time (s)", "Predict time (s)", "Total time (s)"]
    for (dataset, method), group in raw.groupby(["Dataset", "Method"], sort=False):
        row = {"Dataset": dataset, "Method": method, "Repeats": len(group)}
        for metric in metrics:
            vals = group[metric].to_numpy(dtype=float)
            row[f"{metric} mean"] = float(np.mean(vals))
            row[f"{metric} std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{metric} median"] = float(np.median(vals))
        agg_rows.append(row)
    summary = pd.DataFrame(agg_rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    summary["_order"] = summary["Method"].map(order)
    summary = summary.sort_values(["Dataset", "_order"]).drop(columns="_order").reset_index(drop=True)
    metadata = pd.DataFrame(dataset_rows)

    outdir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(outdir / "adaptive_koad_benchmark_per_split.csv", index=False)
    summary.to_csv(outdir / "adaptive_koad_benchmark_summary.csv", index=False)
    metadata.to_csv(outdir / "adaptive_koad_benchmark_datasets.csv", index=False)
    pretty = summary[["Dataset", "Method", "Repeats", "Accuracy mean", "Accuracy std",
                      "Balanced accuracy mean", "Macro F1 mean", "Fit time (s) mean",
                      "Predict time (s) mean", "Total time (s) mean"]].copy()
    for col in ["Accuracy mean", "Accuracy std", "Balanced accuracy mean", "Macro F1 mean"]:
        pretty[col] = pretty[col].map(lambda v: f"{100*v:.2f}%")
    for col in [c for c in pretty.columns if "time" in c]:
        pretty[col] = pretty[col].map(lambda v: f"{v:.6f}")
    pretty.to_csv(outdir / "adaptive_koad_benchmark_pretty.csv", index=False)
    return raw, summary, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=Path, default=Path("."))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=0.012)
    parser.add_argument("--prototypes", type=int, default=48)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--b-ratio", type=float, default=0.35)
    parser.add_argument("--linear-C", type=float, default=0.01)
    args = parser.parse_args()
    if args.repeats < 2 or not 0.05 <= args.test_size <= 0.5:
        raise ValueError("Use repeats >=2 and test-size in [0.05,0.5]")
    cfg = Namespace(**vars(args))
    print("ADAPTIVE KERNEL OF ALL DISTANCE BENCHMARK")
    print(f"Python={platform.python_version()} | sklearn={sklearn.__version__} | NumPy={np.__version__} | Torch={__import__('torch').__version__}")
    print(f"Repeats={args.repeats}; test fraction={args.test_size}; seed={args.seed}; epochs={args.epochs}; rank={args.rank}")
    print("All fitted parameters, preprocessing and prototypes use training folds only.")
    _, summary, _ = run_benchmark(args.repeats, args.test_size, args.seed, args.outdir, cfg)
    view = summary[["Dataset", "Method", "Accuracy mean", "Accuracy std", "Balanced accuracy mean",
                    "Macro F1 mean", "Fit time (s) mean", "Predict time (s) mean", "Total time (s) mean"]].copy()
    for col in ["Accuracy mean", "Accuracy std", "Balanced accuracy mean", "Macro F1 mean"]:
        view[col] = view[col].map(lambda v: f"{100*v:.2f}%")
    for col in [c for c in view.columns if "time" in c]:
        view[col] = view[col].map(lambda v: f"{v:.5f}")
    print("\nMEAN RESULTS")
    print(view.to_string(index=False))
    print(f"\nSaved output to {args.outdir.resolve()}")

if __name__ == "__main__":
    main()
