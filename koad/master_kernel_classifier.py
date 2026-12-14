#!/usr/bin/env python3
"""Compare a linear SVM, the explicit radial lift, an RBF SVM,
    and a Master-Kernel inverse-distance feature classifier.

Default data: 60 inner-ring + 80 outer-ring samples from make_circles.
CSV mode: python master_kernel_classifier.py --csv data.csv --target label

The Master-Kernel feature for sample x and prototype p_j is

    y_j(x) = c / sqrt(sum_k((a_k * (x_k-p_jk))**2
                            - (b_k * (x_k-p_jk))**2) + eps**2).

This is a feature map built from the user's inverse-square-root distance
formula. It is NOT claimed to be a Mercer-positive-definite SVM kernel.
A linear SVM is trained on the resulting explicit feature vectors.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.datasets import make_circles
import warnings


class RadialLift(BaseEstimator, TransformerMixin):
    """Append z = ||x||^2, reproducing the video's explicit bowl lift."""

    def fit(self, X: np.ndarray, y: Any = None) -> "RadialLift":
        X = check_array(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "n_features_in_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("RadialLift received a different feature count than during fit.")
        radius_squared = np.sum(X * X, axis=1, keepdims=True)
        return np.hstack((X, radius_squared))


class MasterKernelDistanceFeatures(BaseEstimator, TransformerMixin):
    """Map each sample to inverse Master-Kernel distances from prototypes.

    For a vector input, a and b are generalized to feature-wise coefficients:

      D_j(x)^2 = sum_k [ (a_k * (x_k-p_jk))^2
                         - (b_k * (x_k-p_jk))^2 ]
      y_j(x)   = c / sqrt(D_j(x)^2 + epsilon^2)

    Positive definiteness is guaranteed for this quadratic distance when
    a_k > b_k >= 0 for every feature. epsilon regularizes the singularity
    at a prototype. Prototypes are learned from training data only, using
    class-wise KMeans so every class contributes landmarks.

    a='auto' learns diagonal feature relevance from training labels using
    ANOVA F-scores. For b=None, b_k = b_ratio * a_k.
    """

    def __init__(
        self,
        n_prototypes: int = 48,
        a: Any = "auto",
        b: Any = None,
        b_ratio: float = 0.35,
        c: float = 1.0,
        epsilon: float = 0.05,
        random_state: int = 42,
        chunk_size: int = 512,
    ) -> None:
        self.n_prototypes = n_prototypes
        self.a = a
        self.b = b
        self.b_ratio = b_ratio
        self.c = c
        self.epsilon = epsilon
        self.random_state = random_state
        self.chunk_size = chunk_size

    @staticmethod
    def _expand_parameter(value: Any, n_features: int, name: str) -> np.ndarray:
        if np.isscalar(value):
            arr = np.full(n_features, float(value), dtype=float)
        else:
            arr = np.asarray(value, dtype=float).reshape(-1)
            if arr.size != n_features:
                raise ValueError(
                    f"{name} has {arr.size} values, but the preprocessed dataset has "
                    f"{n_features} features. Supply one value or exactly {n_features} values."
                )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite numbers.")
        return arr

    def _learn_a(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Supervised diagonal relevance estimate, fitted only on training data.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            scores, _ = f_classif(X, y)
        scores = np.asarray(scores, dtype=float)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        scores = np.maximum(scores, 0.0)
        positive = scores[scores > 1e-12]
        if positive.size == 0:
            weights = np.ones(X.shape[1], dtype=float)
        else:
            cap = float(np.quantile(positive, 0.95))
            scores = np.minimum(scores, max(cap, 1e-12))
            mean_positive = float(np.mean(scores[scores > 1e-12]))
            weights = scores / max(mean_positive, 1e-12)
            # Keep every feature numerically usable while preserving relevance ordering.
            weights = np.clip(weights, 0.05, 20.0)
        return np.sqrt(weights)

    def _make_prototypes(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        classes, counts = np.unique(y, return_counts=True)
        if self.n_prototypes < len(classes):
            raise ValueError(
                f"n_prototypes={self.n_prototypes} is smaller than the number of classes "
                f"({len(classes)}). Increase --prototypes."
            )
        per_class = max(1, int(self.n_prototypes) // len(classes))
        prototypes: list[np.ndarray] = []
        for class_index, label in enumerate(classes):
            X_class = X[y == label]
            k = min(per_class, X_class.shape[0])
            if k == 1:
                centers = np.mean(X_class, axis=0, keepdims=True)
            elif k == X_class.shape[0]:
                centers = X_class.copy()
            else:
                km = KMeans(
                    n_clusters=k,
                    n_init=5,
                    random_state=int(self.random_state) + class_index,
                )
                km.fit(X_class)
                centers = km.cluster_centers_
            prototypes.append(centers)
        return np.vstack(prototypes)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MasterKernelDistanceFeatures":
        X = check_array(X, dtype=float, ensure_2d=True)
        if y is None:
            raise ValueError("MasterKernelDistanceFeatures requires labels during fit.")
        y = np.asarray(y)
        if y.shape[0] != X.shape[0]:
            raise ValueError("X and y have different numbers of rows.")
        if self.n_prototypes < 1:
            raise ValueError("n_prototypes must be at least 1.")
        if not (0.0 <= self.b_ratio < 1.0):
            raise ValueError("b_ratio must satisfy 0 <= b_ratio < 1.")
        if self.c <= 0 or not np.isfinite(self.c):
            raise ValueError("c must be a positive finite number.")
        if self.epsilon <= 0 or not np.isfinite(self.epsilon):
            raise ValueError("epsilon must be a positive finite number.")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1.")

        self.n_features_in_ = X.shape[1]
        if isinstance(self.a, str) and self.a.lower() == "auto":
            self.a_ = self._learn_a(X, y)
        else:
            self.a_ = self._expand_parameter(self.a, self.n_features_in_, "a")

        if np.any(self.a_ <= 0):
            raise ValueError("Every a_k must be positive.")

        if self.b is None:
            self.b_ = self.b_ratio * self.a_
        else:
            self.b_ = self._expand_parameter(self.b, self.n_features_in_, "b")

        if np.any(self.b_ < 0) or np.any(self.b_ >= self.a_):
            raise ValueError("Every feature must satisfy a_k > b_k >= 0.")

        self.metric_weights_ = self.a_**2 - self.b_**2
        if np.any(self.metric_weights_ <= 0):
            raise ValueError("The Master-Kernel quadratic distance must be positive.")

        self.prototypes_ = self._make_prototypes(X, y)
        self.classes_ = np.unique(y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["prototypes_", "metric_weights_", "a_", "b_"])
        X = check_array(X, dtype=float, ensure_2d=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from the training feature count.")

        result = np.empty((X.shape[0], self.prototypes_.shape[0]), dtype=float)
        eps2 = float(self.epsilon) ** 2
        for start in range(0, X.shape[0], int(self.chunk_size)):
            stop = min(start + int(self.chunk_size), X.shape[0])
            delta = X[start:stop, None, :] - self.prototypes_[None, :, :]
            # Sum_k [ (a_k * delta_k)^2 - (b_k * delta_k)^2 ]
            radicand = np.einsum(
                "npd,d->np", delta * delta, self.metric_weights_, optimize=True
            )
            result[start:stop] = float(self.c) / np.sqrt(np.maximum(radicand, 0.0) + eps2)
        return result


# ---------- Data loading and preprocessing ----------

def make_preprocessor(X_frame: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X_frame.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_frame.columns if c not in numeric_cols]
    if not numeric_cols and not categorical_cols:
        raise ValueError("No usable feature columns were found.")

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric_cols))
    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )


def load_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, str]:
    if args.csv:
        df = pd.read_csv(args.csv)
        if df.empty:
            raise ValueError("The CSV file is empty.")
        target = args.target or str(df.columns[-1])
        if target not in df.columns:
            raise ValueError(
                f"Target column {target!r} was not found. Available columns: {list(df.columns)}"
            )
        df = df.loc[df[target].notna()].copy()
        y = df[target].to_numpy()
        X = df.drop(columns=[target])
        # Drop columns that are completely empty; an imputer cannot infer their values.
        X = X.dropna(axis=1, how="all")
        if X.shape[1] == 0:
            raise ValueError("The CSV has no non-empty feature columns after removing the target.")
        source = f"CSV: {args.csv} (target={target})"
    else:
        # Reproduces the 60 inner / 80 outer concentric-circle demonstration.
        X_array, y = make_circles(
            n_samples=(60, 80),
            factor=0.42,
            noise=0.07,
            random_state=args.seed,
        )
        X = pd.DataFrame(X_array, columns=["x1", "x2"])
        source = "demo: 60 inner-circle + 80 outer-circle samples"

    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        raise ValueError("Classification requires at least two target classes.")
    if pd.isna(y).any():
        raise ValueError("Target contains missing labels after data loading.")
    class_counts = pd.Series(y).value_counts()
    if class_counts.min() < 2:
        raise ValueError("Every class needs at least two samples for a stratified train/test split.")
    return X, y, source


def make_models(X_train_frame: pd.DataFrame, args: argparse.Namespace) -> dict[str, Pipeline]:
    def pre() -> ColumnTransformer:
        return make_preprocessor(X_train_frame)

    return {
        "Linear SVM (flat baseline)": Pipeline(
            [
                ("preprocess", pre()),
                ("scale", StandardScaler()),
                ("classifier", LinearSVC(C=args.C, dual="auto", max_iter=30000,
                                         random_state=args.seed)),
            ]
        ),
        "Radial lift + Linear SVM": Pipeline(
            [
                ("preprocess", pre()),
                ("scale_before_lift", StandardScaler()),
                ("radial_lift", RadialLift()),
                ("scale_lifted", StandardScaler()),
                ("classifier", LinearSVC(C=args.C, dual="auto", max_iter=30000,
                                         random_state=args.seed)),
            ]
        ),
        "Standard RBF SVM": Pipeline(
            [
                ("preprocess", pre()),
                ("scale", StandardScaler()),
                ("classifier", SVC(C=args.C, kernel="rbf", gamma="scale")),
            ]
        ),
        "Master-Kernel distance + Linear SVM": Pipeline(
            [
                ("preprocess", pre()),
                ("scale", StandardScaler()),
                (
                    "master_kernel",
                    MasterKernelDistanceFeatures(
                        n_prototypes=args.prototypes,
                        a=args.a,
                        b=args.b,
                        b_ratio=args.b_ratio,
                        c=args.c,
                        epsilon=args.epsilon,
                        random_state=args.seed,
                    ),
                ),
                ("classifier", LinearSVC(C=args.C, dual="auto", max_iter=30000,
                                         random_state=args.seed)),
            ]
        ),
    }


# ---------- Benchmark ----------

def benchmark(
    X: pd.DataFrame,
    y: np.ndarray,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Average metrics and timings over repeated stratified holdout splits.

    All four methods use the exact same train/test indices on each repetition.
    Preprocessing, feature relevance and prototypes are fitted on that split's
    training data only.
    """
    from sklearn.model_selection import StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(
        n_splits=args.repeats,
        test_size=args.test_size,
        random_state=args.seed,
    )
    measurements: dict[str, dict[str, list[float]]] = {}

    for repeat, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]
        models = make_models(X_train, args)

        for name, template in models.items():
            model = make_fresh_model(template, args.seed + repeat)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            predictions = model.predict(X_test)
            predict_time = time.perf_counter() - t1

            row = measurements.setdefault(
                name,
                {
                    "accuracy": [],
                    "balanced_accuracy": [],
                    "macro_f1": [],
                    "fit_time": [],
                    "predict_time": [],
                },
            )
            row["accuracy"].append(accuracy_score(y_test, predictions))
            row["balanced_accuracy"].append(balanced_accuracy_score(y_test, predictions))
            row["macro_f1"].append(
                f1_score(y_test, predictions, average="macro", zero_division=0)
            )
            row["fit_time"].append(fit_time)
            row["predict_time"].append(predict_time)

    rows = []
    for name, values in measurements.items():
        mean_fit = float(np.mean(values["fit_time"]))
        mean_predict = float(np.mean(values["predict_time"]))
        rows.append(
            {
                "Method": name,
                "Accuracy": float(np.mean(values["accuracy"])),
                "Balanced accuracy": float(np.mean(values["balanced_accuracy"])),
                "Macro F1": float(np.mean(values["macro_f1"])),
                "Fit time (s)": mean_fit,
                "Predict time (s)": mean_predict,
                "Total time (s)": mean_fit + mean_predict,
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["Accuracy", "Total time (s)"], ascending=[False, True]
    ).reset_index(drop=True)

def make_fresh_model(template: Pipeline, seed: int) -> Pipeline:
    # sklearn.clone keeps the same model settings but resets all fitted state.
    from sklearn.base import clone

    model = clone(template)
    if "classifier" in model.named_steps and isinstance(model.named_steps["classifier"], LinearSVC):
        model.set_params(classifier__random_state=seed)
    if "master_kernel" in model.named_steps:
        model.set_params(master_kernel__random_state=seed)
    return model


def parse_vector(value: str) -> str | float | list[float]:
    value = value.strip()
    if value.lower() == "auto":
        return "auto"
    parts = [part.strip() for part in value.split(",")]
    try:
        nums = [float(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected 'auto', one number, or a comma-separated list of numbers."
        ) from exc
    return nums[0] if len(nums) == 1 else nums


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark linear, radial-lift, RBF, and Master-Kernel classifiers."
    )
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to a CSV dataset. If omitted, the 60/80 circles demo is used.")
    parser.add_argument("--target", type=str, default=None,
                        help="Target/label column in the CSV (default: last column).")
    parser.add_argument("--test-size", type=float, default=0.25,
                        help="Test-set proportion (default: 0.25).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Number of timed repetitions on the same split (default: 3).")
    parser.add_argument("--C", type=float, default=1.0,
                        help="SVM regularization parameter (default: 1.0).")
    parser.add_argument("--prototypes", type=int, default=48,
                        help="Total requested class-balanced Master-Kernel landmarks (default: 48).")
    parser.add_argument("--a", type=parse_vector, default="auto",
                        help="Master-Kernel a: 'auto', one number, or comma-separated feature values.")
    parser.add_argument("--b", type=parse_vector, default=None,
                        help="Master-Kernel b: optional scalar/vector. Must satisfy 0 <= b_k < a_k.")
    parser.add_argument("--b-ratio", type=float, default=0.35,
                        help="If --b is omitted, use b_k = b_ratio*a_k (default: 0.35).")
    parser.add_argument("--c", type=float, default=1.0,
                        help="Master-Kernel numerator constant c (default: 1.0).")
    parser.add_argument("--epsilon", type=float, default=0.05,
                        help="Positive distance regularizer for prototype singularities (default: 0.05).")
    parser.add_argument("--results", type=str, default="classifier_benchmark.csv",
                        help="Where to save the comparison table (default: classifier_benchmark.csv).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not (0.05 <= args.test_size <= 0.5):
        raise ValueError("test-size must be between 0.05 and 0.5.")
    if args.repeats < 1:
        raise ValueError("repeats must be at least 1.")
    if args.C <= 0:
        raise ValueError("C must be positive.")

    X, y, source = load_dataset(args)
    test_count = int(math.ceil(len(y) * args.test_size))
    train_count = len(y) - test_count
    class_count = len(np.unique(y))
    if test_count < class_count or train_count < class_count:
        raise ValueError("Dataset is too small for a stratified split with the requested test-size.")

    print("\nMASTER-KERNEL CLASSIFIER BENCHMARK")
    print("=" * 78)
    print(f"Dataset:       {source}")
    print(f"Rows/features: {X.shape[0]} rows, {X.shape[1]} original features")
    print(f"Classes:       {len(np.unique(y))} -> {dict(pd.Series(y).value_counts())}")
    print(f"Split:         approximately {train_count} train / {test_count} test per repetition")
    print(f"Repeats:       {args.repeats} independent stratified holdout splits")
    print("Master formula: y_j(x) = c / sqrt(sum_k[((a_k*delta_k)^2 - (b_k*delta_k)^2)] + epsilon^2)")
    print(f"Parameters:    a={args.a}, b={args.b if args.b is not None else f'{args.b_ratio} * a'}, c={args.c}, epsilon={args.epsilon}")
    print("Note: a='auto' estimates feature-wise a_k from training labels only.")
    print("Note: c is a global amplitude; it interacts with the SVM regularization C. The geometry is set by a_k^2-b_k^2.")
    print("\nTraining and timing all methods on the SAME split...\n")

    results = benchmark(X, y, args)

    display = results.copy()
    for col in ["Accuracy", "Balanced accuracy", "Macro F1"]:
        display[col] = display[col].map(lambda v: f"{v * 100:.2f}%")
    for col in ["Fit time (s)", "Predict time (s)", "Total time (s)"]:
        display[col] = display[col].map(lambda v: f"{v:.6f}")

    print(display.to_string(index=False))
    results.to_csv(args.results, index=False)
    print(f"\nSaved raw benchmark results to: {args.results}")

    best_accuracy = results.iloc[0]
    fastest = results.loc[results["Total time (s)"].idxmin()]
    print("\nRESULT")
    print(f"Highest accuracy: {best_accuracy['Method']} ({best_accuracy['Accuracy'] * 100:.2f}%)")
    print(f"Fastest total:    {fastest['Method']} ({fastest['Total time (s)']:.6f} s)")
    print("\nInterpretation:")
    print("- Linear SVM is the flat-space baseline.")
    print("- Radial lift explicitly adds z = ||x||^2, as in the concentric-circle explanation.")
    print("- RBF SVM is the conventional nonlinear kernel baseline.")
    print("- Master-Kernel uses inverse-distance features to class-balanced training prototypes,")
    print("  followed by a linear SVM. It is an explicit feature map, not a claimed PSD Mercer kernel.")
    print("- Timings include preprocessing, prototype construction, fitting, and prediction.")
    print("- Each repeat uses the same stratified split for every method.")
    print("- Test rows are never used to fit scaling, feature relevance, prototypes, or classifiers.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
