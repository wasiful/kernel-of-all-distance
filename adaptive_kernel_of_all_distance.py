#!/usr/bin/env python3
"""Adaptive Kernel of All Distance (AKoAD) classifier.

Research implementation of the generalized Kernel of All Distance:

    K(x, p_j) = c_theta(x, p_j) / sqrt(
        sum_k ([a_theta,k(x,p_j)]**2 - [b_theta,k(x,p_j)]**2)
              * (x_k - p_jk)**2 + epsilon_theta,j**2)

Unlike the earlier fixed-weight feature extractor, this model learns:
  * sample/prototype-dependent functions a_theta(x,p) and b_theta(x,p),
  * a sample/prototype-dependent response function c_theta(x,p),
  * prototype locations, and
  * the final multiclass decision layer.

The learned functions are represented by a low-rank smooth conditioning map.
This is an explicit prototype feature map, not a claim that its input-dependent
similarity is a Mercer-positive-definite SVM kernel.
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.svm import LinearSVC


def _softplus_inverse(x: np.ndarray | float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.log(np.expm1(np.maximum(x, 1e-8)))


def _balanced_prototypes(X: np.ndarray, y: np.ndarray, total: int, seed: int) -> np.ndarray:
    classes = np.unique(y)
    if total < len(classes):
        raise ValueError("n_prototypes must be at least the number of classes")
    per_class = max(1, total // len(classes))
    centers: list[np.ndarray] = []
    for i, label in enumerate(classes):
        Xc = X[y == label]
        k = min(per_class, len(Xc))
        if k == 1:
            part = Xc.mean(axis=0, keepdims=True)
        elif k == len(Xc):
            part = Xc.copy()
        else:
            km = KMeans(n_clusters=k, n_init=5, random_state=seed + i)
            part = km.fit(Xc).cluster_centers_
        centers.append(part)
    return np.vstack(centers)


def _initial_feature_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Training-only ANOVA initialization, normalized to mean one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        scores, _ = f_classif(X, y)
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0,
                           posinf=0.0, neginf=0.0)
    scores = np.maximum(scores, 0.0)
    positive = scores[scores > 1e-12]
    if positive.size == 0:
        return np.ones(X.shape[1], dtype=np.float32)
    cap = float(np.quantile(positive, 0.95))
    scores = np.minimum(scores, max(cap, 1e-12))
    mean_positive = max(float(np.mean(scores[scores > 1e-12])), 1e-12)
    weights = np.clip(scores / mean_positive, 0.05, 20.0)
    weights = weights / max(float(np.mean(weights)), 1e-12)
    return weights.astype(np.float32)


class _AdaptiveKoADNet(torch.nn.Module):
    def __init__(self, X: np.ndarray, y_encoded: np.ndarray, prototypes: np.ndarray,
                 init_weights: np.ndarray, n_classes: int, rank: int,
                 epsilon: float, b_ratio: float) -> None:
        super().__init__()
        n_features = X.shape[1]
        n_prototypes = prototypes.shape[0]
        self.n_features = n_features
        self.n_prototypes = n_prototypes
        self.rank = min(max(1, int(rank)), max(1, n_features))

        self.prototypes = torch.nn.Parameter(torch.tensor(prototypes, dtype=torch.float32))
        self.register_buffer("prototype_initial", torch.tensor(prototypes, dtype=torch.float32))

        # q(x,p) = tanh((x-p) V): a compact functional representation.
        self.V = torch.nn.Parameter(torch.randn(n_features, self.rank) * 0.06)
        self.U = torch.nn.Parameter(torch.randn(self.rank, n_features) * 0.015)
        self.R = torch.nn.Parameter(torch.randn(self.rank, n_features) * 0.01)
        self.v_c = torch.nn.Parameter(torch.randn(self.rank) * 0.04)

        # Positive effective distance weights, represented through softplus.
        self.w0 = torch.nn.Parameter(torch.tensor(_softplus_inverse(init_weights), dtype=torch.float32))
        ratio_prob = np.clip(b_ratio / 0.95, 1e-4, 1 - 1e-4)
        ratio_logit = math.log(ratio_prob / (1.0 - ratio_prob))
        self.r0 = torch.nn.Parameter(torch.full((n_features,), ratio_logit, dtype=torch.float32))

        # Per-prototype response offsets and regularization lengths.
        self.c0 = torch.nn.Parameter(torch.full((n_prototypes,), float(_softplus_inverse(1.0)), dtype=torch.float32))
        self.eps0 = torch.nn.Parameter(torch.full((n_prototypes,), float(_softplus_inverse(epsilon)), dtype=torch.float32))
        self.c_b_scale = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        self.classifier = torch.nn.Linear(n_prototypes, n_classes)
        self.register_buffer("w0_initial", torch.tensor(init_weights, dtype=torch.float32))
        self.register_buffer("r0_initial", torch.full((n_features,), ratio_logit, dtype=torch.float32))
        self.register_buffer("c0_initial", torch.full((n_prototypes,), float(_softplus_inverse(1.0)), dtype=torch.float32))
        self.register_buffer("eps_initial", torch.full((n_prototypes,), float(epsilon), dtype=torch.float32))

    def kernel_features(self, x: torch.Tensor) -> torch.Tensor:
        # Pairwise displacement, with one function evaluation for each (x,p_j).
        delta = x[:, None, :] - self.prototypes[None, :, :]
        q = torch.tanh(torch.matmul(delta, self.V))

        # The effective metric is a learned function of the full displacement.
        w = torch.nn.functional.softplus(self.w0[None, None, :] + torch.matmul(q, self.U)) + 1e-4
        ratio = 0.95 * torch.sigmoid(self.r0[None, None, :] + torch.matmul(q, self.R))

        # Explicit a,b construction. a^2-b^2 = w > 0 by construction.
        b = ratio * torch.sqrt(w)
        a = torch.sqrt(w + b * b)

        # c is itself a learned response function and is also coupled to b.
        b_context = b.mean(dim=2)
        c_logit = self.c0[None, :] + torch.matmul(q, self.v_c) + self.c_b_scale * b_context
        c = torch.nn.functional.softplus(c_logit) + 1e-4

        radicand = torch.sum((a * a - b * b) * (delta * delta), dim=2)
        epsilon = torch.nn.functional.softplus(self.eps0)[None, :] + 1e-4
        return c / torch.sqrt(torch.clamp(radicand, min=0.0) + epsilon * epsilon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.kernel_features(x))

    def regularization(self) -> torch.Tensor:
        current_eps = torch.nn.functional.softplus(self.eps0)
        return (
            2e-4 * (self.V.square().mean() + self.U.square().mean() + self.R.square().mean()
                    + self.v_c.square().mean())
            + 2e-4 * (self.prototypes - self.prototype_initial).square().mean()
            + 2e-4 * (self.w0 - self.w0_initial).square().mean()
            + 2e-4 * (self.r0 - self.r0_initial).square().mean()
            + 2e-4 * (self.c0 - self.c0_initial).square().mean()
            + 2e-2 * (current_eps - self.eps_initial).square().mean()
        )


class AdaptiveKernelOfAllDistanceClassifier(ClassifierMixin, BaseEstimator):
    """Trainable functional KoAD prototype classifier.

    Parameters are intentionally moderate for reproducible CPU benchmarks.
    a(x,p), b(x,p), and c(x,p) are learned functions rather than fixed values.
    """
    def __init__(self, n_prototypes: int = 48, rank: int = 4, epochs: int = 65,
                 batch_size: int = 192, learning_rate: float = 0.012,
                 epsilon: float = 0.05, b_ratio: float = 0.35,
                 linear_C: float = 0.01, random_state: int = 42,
                 verbose: bool = False) -> None:
        self.n_prototypes = n_prototypes
        self.rank = rank
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.b_ratio = b_ratio
        self.linear_C = linear_C
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AdaptiveKernelOfAllDistanceClassifier":
        X = check_array(X, dtype=np.float32, ensure_2d=True)
        y = np.asarray(y)
        if len(y) != len(X):
            raise ValueError("X and y have different sample counts")
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("epochs, batch_size and learning_rate must be positive")
        if self.epsilon <= 0 or not 0 <= self.b_ratio < 0.95 or self.linear_C <= 0:
            raise ValueError("epsilon and linear_C must be positive; b_ratio must be in [0, 0.95)")

        torch.set_num_threads(1)
        torch.manual_seed(int(self.random_state))
        np.random.seed(int(self.random_state))

        self.label_encoder_ = LabelEncoder().fit(y)
        y_enc = self.label_encoder_.transform(y).astype(np.int64)
        self.classes_ = self.label_encoder_.classes_
        self.n_features_in_ = X.shape[1]

        p0 = _balanced_prototypes(X, y_enc, int(self.n_prototypes), int(self.random_state))
        w_init = _initial_feature_weights(X, y_enc)
        self.model_ = _AdaptiveKoADNet(X, y_enc, p0, w_init, len(self.classes_),
                                       int(self.rank), float(self.epsilon), float(self.b_ratio))

        xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y_enc, dtype=torch.long)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=float(self.learning_rate),
                                       weight_decay=2e-4)
        rng = np.random.default_rng(int(self.random_state))
        losses: list[float] = []

        self.model_.train()
        for epoch in range(int(self.epochs)):
            order = rng.permutation(len(X))
            epoch_loss = 0.0
            seen = 0
            for start in range(0, len(X), int(self.batch_size)):
                idx = order[start:start + int(self.batch_size)]
                xb, yb = xt[idx], yt[idx]
                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(xb)
                loss = torch.nn.functional.cross_entropy(logits, yb) + self.model_.regularization()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_loss += float(loss.detach()) * len(idx)
                seen += len(idx)
            losses.append(epoch_loss / max(seen, 1))
            if self.verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
                print(f"epoch {epoch + 1:03d}/{self.epochs}: loss={losses[-1]:.5f}")

        self.training_loss_ = losses
        self.model_.eval()
        with torch.no_grad():
            train_features = self.model_.kernel_features(xt).cpu().numpy()
        # A regularized linear margin layer reads the learned KoAD coordinates.
        # The feature functions themselves have already been trained jointly
        # with the differentiable classification head above.
        self.classifier_ = LinearSVC(C=float(self.linear_C), dual="auto", max_iter=30000,
                                     random_state=int(self.random_state))
        self.classifier_.fit(train_features, y_enc)
        self.training_accuracy_ = float(np.mean(self.classifier_.predict(train_features) == y_enc))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["model_", "label_encoder_", "n_features_in_"])
        X = check_array(X, dtype=np.float32, ensure_2d=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from training feature count")
        self.model_.eval()
        with torch.no_grad():
            features = self.model_.kernel_features(torch.tensor(X, dtype=torch.float32)).cpu().numpy()
        pred = self.classifier_.predict(features)
        return self.label_encoder_.inverse_transform(pred)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["model_", "label_encoder_", "n_features_in_"])
        X = check_array(X, dtype=np.float32, ensure_2d=True)
        self.model_.eval()
        with torch.no_grad():
            features = self.model_.kernel_features(torch.tensor(X, dtype=torch.float32)).cpu().numpy()
        scores = self.classifier_.decision_function(features)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    @property
    def learned_parameters_(self) -> dict[str, Any]:
        check_is_fitted(self, ["model_"])
        m = self.model_
        with torch.no_grad():
            return {
                "a_function": "sqrt(w(x,p) + b(x,p)^2)",
                "b_function": "r(x,p) * sqrt(w(x,p))",
                "c_function": "softplus(c0_j + q(x,p)·v_c + gamma_b*mean(b(x,p)))",
                "rank": self.rank,
                "prototypes": m.prototypes.detach().cpu().numpy().copy(),
                "effective_metric_base": torch.nn.functional.softplus(m.w0).detach().cpu().numpy().copy(),
                "b_ratio_base": (0.95 * torch.sigmoid(m.r0)).detach().cpu().numpy().copy(),
                "epsilon_by_prototype": torch.nn.functional.softplus(m.eps0).detach().cpu().numpy().copy(),
            }
