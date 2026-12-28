"""Closed-form LEACE (Least-Squares Concept Erasure) for Prompt Subspace Scrubbing.

Reference: Belrose et al., "LEACE: Perfect linear concept erasure in closed form" (NeurIPS 2023).
Fits strictly on training-fold `(X_train, prompt_ids_train)` to construct a linear projection
operator `P` that erases all linear directions predictive of `prompt_id` from representation `X`,
while minimally perturbing `X` in Mahalanobis norm. At validation and test time, `transform(X)`
operates blindly on `X` alone — ZERO `prompt_id` is needed during inference!
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import pinv, sqrtm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder


class LEACEPromptEraser(BaseEstimator, TransformerMixin):
    """Exact closed-form linear erasure of discrete prompt_id concept from dense features."""

    def __init__(self, reg: float = 1e-4, strength: float = 1.0) -> None:
        self.reg = reg
        self.strength = strength  # 1.0 = full LEACE erasure; (0,1) = partial damped erasure

    def fit(self, X: np.ndarray, prompt_ids: np.ndarray) -> "LEACEPromptEraser":
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        self.mu_x_ = X.mean(axis=0, keepdims=True)
        Xc = X - self.mu_x_

        ohe = OneHotEncoder(sparse_output=False)
        Z = ohe.fit_transform(np.asarray(prompt_ids).reshape(-1, 1))
        Zc = Z - Z.mean(axis=0, keepdims=True)

        # Empirical covariances (regularized for numerical stability in small-N regime)
        cov_xx = (Xc.T @ Xc) / max(1, n - 1) + self.reg * np.eye(d)
        cov_xz = (Xc.T @ Zc) / max(1, n - 1)  # shape (d, p)

        # Compute symmetric square-root and inverse square-root via eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(cov_xx)
        eigvals = np.clip(eigvals, self.reg, None)
        W = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T          # Sigma_XX^{1/2}
        W_inv = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T  # Sigma_XX^{-1/2}

        # Whitened cross-covariance M = Sigma_XX^{-1/2} Sigma_XZ
        M = W_inv @ cov_xz
        # Orthogonal projector onto column space of M using SVD
        U, s, _ = np.linalg.svd(M, full_matrices=False)
        tol = max(M.shape) * np.finfo(np.float64).eps * (s[0] if len(s) > 0 else 1.0)
        rank = int(np.sum(s > max(tol, 1e-6)))
        if rank == 0:
            self.P_ = np.eye(d, dtype=np.float64)
            self.erased_rank_ = 0
            return self

        U_r = U[:, :rank]
        proj_whitened = U_r @ U_r.T
        # Oblique LEACE projection matrix: P = I - strength * W @ (U_r U_r^T) @ W^{-1}
        self.P_ = np.eye(d, dtype=np.float64) - self.strength * (W @ proj_whitened @ W_inv)
        self.erased_rank_ = rank
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xc = X - self.mu_x_
        X_erased = Xc @ self.P_.T + self.mu_x_
        return X_erased.astype(np.float32)
