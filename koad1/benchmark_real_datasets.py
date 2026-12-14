#!/usr/bin/env python3
"""Reproducible real-dataset benchmark for the supplied Master Kernel classifier.

Methods compared:
  1. Linear SVM (flat baseline)
  2. Radial lift + Linear SVM
  3. Standard RBF SVM
  4. Master-Kernel inverse-distance features + Linear SVM

All methods use identical repeated stratified holdout splits. Every learned
preprocessor, supervised feature weight, prototype, and classifier is fitted
on training data only. Timings include pipeline fit and test prediction, but
exclude dataset loading and split generation. A warm-up run is discarded.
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
from sklearn.datasets import load_breast_cancer, load_wine, load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

import master_kernel_classifier as mk

DATASETS = [
    ("Breast Cancer Wisconsin (Diagnostic)", load_breast_cancer,
     "569 samples; 30 numeric features; 2 classes"),
    ("Wine Recognition", load_wine,
     "178 samples; 13 numeric features; 3 classes"),
    ("Optical Handwritten Digits", load_digits,
     "1,797 samples; 64 pixel-intensity features; 10 classes"),
]
METHOD_ORDER = [
    "Linear SVM (flat baseline)",
    "Radial lift + Linear SVM",
    "Standard RBF SVM",
    "Master-Kernel distance + Linear SVM",
]


def run_benchmark(repeats: int, test_size: float, seed: int, outdir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = Namespace(
        C=1.0, seed=seed, prototypes=48, a="auto", b=None,
        b_ratio=0.35, c=1.0, epsilon=0.05,
    )
    raw_rows: list[dict] = []
    dataset_rows: list[dict] = []

    with threadpool_limits(limits=1):
        for ds_index, (ds_name, loader, description) in enumerate(DATASETS):
            ds = loader(as_frame=True)
            X = ds.data.copy()
            y = np.asarray(ds.target)
            splitter = StratifiedShuffleSplit(
                n_splits=repeats, test_size=test_size, random_state=seed
            )
            splits = list(splitter.split(X, y))
            class_counts = pd.Series(y).value_counts().sort_index().to_dict()
            print(
                f"\n{ds_name}: n={len(y)}, p={X.shape[1]}, "
                f"classes={len(np.unique(y))}, counts={class_counts}",
                flush=True,
            )

            # Discard one warm-up run per model to reduce first-use timing bias.
            tr0, te0 = splits[0]
            for name, template in mk.make_models(X.iloc[tr0], cfg).items():
                model = mk.make_fresh_model(template, seed + ds_index)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X.iloc[tr0], y[tr0])
                    model.predict(X.iloc[te0])

            for rep, (train_idx, test_idx) in enumerate(splits, start=1):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                templates = mk.make_models(X_train, cfg)

                for method in METHOD_ORDER:
                    template = templates[method]
                    model = mk.make_fresh_model(
                        template, seed + rep - 1 + ds_index * 1000
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=ConvergenceWarning)
                        warnings.simplefilter("ignore", category=UserWarning)
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        t0 = time.perf_counter()
                        model.fit(X_train, y_train)
                        fit_seconds = time.perf_counter() - t0
                        t1 = time.perf_counter()
                        prediction = model.predict(X_test)
                        predict_seconds = time.perf_counter() - t1

                    raw_rows.append({
                        "Dataset": ds_name,
                        "Repeat": rep,
                        "Method": method,
                        "Accuracy": accuracy_score(y_test, prediction),
                        "Balanced accuracy": balanced_accuracy_score(y_test, prediction),
                        "Macro F1": f1_score(y_test, prediction, average="macro", zero_division=0),
                        "Fit time (s)": fit_seconds,
                        "Predict time (s)": predict_seconds,
                        "Total time (s)": fit_seconds + predict_seconds,
                    })
                print(f"  split {rep}/{repeats} complete", flush=True)

            dataset_rows.append({
                "Dataset": ds_name,
                "Description": description,
                "Samples": len(y),
                "Features": X.shape[1],
                "Classes": len(np.unique(y)),
                "Class counts": json.dumps(class_counts),
                "Repeats": repeats,
                "Test fraction": test_size,
                "Split seed": seed,
            })

    raw = pd.DataFrame(raw_rows)
    agg_rows = []
    for (dataset, method), group in raw.groupby(["Dataset", "Method"], sort=False):
        row = {"Dataset": dataset, "Method": method, "Repeats": len(group)}
        for metric in ["Accuracy", "Balanced accuracy", "Macro F1", "Fit time (s)", "Predict time (s)", "Total time (s)"]:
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
    raw.to_csv(outdir / "real_dataset_benchmark_per_split.csv", index=False)
    summary.to_csv(outdir / "real_dataset_benchmark_summary.csv", index=False)
    metadata.to_csv(outdir / "real_dataset_benchmark_datasets.csv", index=False)

    # Formatted presentation-ready table.
    pretty = summary[[
        "Dataset", "Method", "Repeats",
        "Accuracy mean", "Accuracy std", "Balanced accuracy mean", "Macro F1 mean",
        "Fit time (s) mean", "Predict time (s) mean", "Total time (s) mean", "Total time (s) std",
    ]].copy()
    for col in ["Accuracy mean", "Accuracy std", "Balanced accuracy mean", "Macro F1 mean"]:
        pretty[col] = pretty[col].map(lambda v: f"{100*v:.2f}%")
    for col in [c for c in pretty.columns if "time" in c]:
        pretty[col] = pretty[col].map(lambda v: f"{v:.6f}")
    pretty.to_csv(outdir / "real_dataset_benchmark_pretty.csv", index=False)
    return raw, summary, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.repeats < 2:
        raise ValueError("Use at least two repeats to estimate variation.")
    if not 0.05 <= args.test_size <= 0.5:
        raise ValueError("test-size must be between 0.05 and 0.5.")

    print("REAL-DATASET MASTER KERNEL BENCHMARK")
    print("====================================")
    print(f"Python: {platform.python_version()} | scikit-learn: {sklearn.__version__}")
    print(f"NumPy: {np.__version__} | pandas: {pd.__version__}")
    print(f"Repeats: {args.repeats} | test fraction: {args.test_size} | seed: {args.seed}")
    print("BLAS/OpenMP threads: limited to 1")
    print("Master Kernel defaults: prototypes=48, a=auto, b=0.35*a, c=1, epsilon=0.05, C=1")
    raw, summary, metadata = run_benchmark(args.repeats, args.test_size, args.seed, args.outdir)
    show = summary[[
        "Dataset", "Method", "Accuracy mean", "Accuracy std",
        "Balanced accuracy mean", "Macro F1 mean", "Fit time (s) mean",
        "Predict time (s) mean", "Total time (s) mean", "Total time (s) std"
    ]].copy()
    for col in ["Accuracy mean", "Accuracy std", "Balanced accuracy mean", "Macro F1 mean"]:
        show[col] = show[col].map(lambda v: f"{100*v:.2f}%")
    for col in [c for c in show.columns if "time" in c]:
        show[col] = show[col].map(lambda v: f"{v:.6f}")
    print("\nMEAN RESULTS (accuracy shown as mean ± split standard deviation)")
    print(show.to_string(index=False))
    print(f"\nSaved benchmark files to: {args.outdir.resolve()}")

if __name__ == "__main__":
    main()
