"""
Jacobian-based smoother matrix for gradient boosting machines.

For a GBM trained with squared loss, the smoother representation
f_hat = S @ y is exact: the prediction vector is a linear function
of the training labels (for a fixed set of tree structures). The
smoother matrix S can be computed by finite differences and its SVD
identifies the dominant predictive directions.

For classification GBMs trained with cross-entropy loss, the dependence
on y is nonlinear (due to the sigmoid link function), so the exact
smoother representation breaks down. However, we can define an effective
smoother via the Jacobian:

    S_ij = d f_hat(x_i) / d y_j

This captures the local linear sensitivity of each prediction to each
training label. For squared loss this recovers the exact smoother; for
cross-entropy it gives a linearised approximation whose SVD still
identifies the dominant predictive structure.

Implementation notes:
- We use sklearn's GradientBoostingRegressor/Classifier for exact
  reproducibility. XGBoost can also be used but requires tree_method='exact'
  and a fixed base_score to avoid numerical artifacts from histogram-based
  splitting and auto-calibrated intercepts.
- Central differences are used throughout to avoid clipping issues at the
  boundary of [0, 1] for binary targets.
- The O(N) retraining cost is the main bottleneck. For large datasets,
  an analytical IRLS-based construction would be preferred.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, r2_score
import time


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_jacobian(X, y, train_fn, predict_fn, eps=1e-5):
    """
    Compute the Jacobian-based smoother matrix by central finite differences.

    S_ij = d predict(x_i) / d y_j

    Uses central differences: (f(y + eps*e_j) - f(y - eps*e_j)) / (2*eps),
    with clipping to [0, 1] for binary targets and adaptive step size when
    a perturbation is clipped.

    Parameters
    ----------
    X : array (N, d)
    y : array (N,), targets
    train_fn : callable(X, y) -> model
    predict_fn : callable(model, X) -> array (N,)
    eps : perturbation size for finite differences

    Returns
    -------
    S : array (N, N), the Jacobian smoother matrix
    f_base : array (N,), baseline predictions
    """
    N = len(y)
    y_base = y.astype(np.float64)

    model_base = train_fn(X, y_base)
    f_base = predict_fn(model_base, X)

    S = np.zeros((N, N))
    for j in range(N):
        y_fwd = y_base.copy()
        y_bwd = y_base.copy()
        y_fwd[j] += eps
        y_bwd[j] -= eps

        # Clip to [0, 1] for binary/probability targets
        y_fwd[j] = np.clip(y_fwd[j], 0.0, 1.0)
        y_bwd[j] = np.clip(y_bwd[j], 0.0, 1.0)

        actual_delta = y_fwd[j] - y_bwd[j]
        if actual_delta < 1e-12:
            continue

        m_fwd = train_fn(X, y_fwd)
        m_bwd = train_fn(X, y_bwd)
        f_fwd = predict_fn(m_fwd, X)
        f_bwd = predict_fn(m_bwd, X)

        S[:, j] = (f_fwd - f_bwd) / actual_delta

    return S, f_base


def svd_summary(S, name, y=None, f_base=None):
    """Print a summary of the SVD of a smoother matrix."""
    N = S.shape[0]
    U, sig, Vt = np.linalg.svd(S, full_matrices=False)
    energy = np.cumsum(sig ** 2) / np.sum(sig ** 2)

    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")

    if y is not None and f_base is not None:
        f_recon = S @ y.astype(float)
        denom = np.linalg.norm(f_base)
        if denom > 1e-10:
            rel_err = np.linalg.norm(f_recon - f_base) / denom
            print(f"  Reconstruction ||S@y - f|| / ||f||:  {rel_err:.6f}")

    print(f"  Shape:                               {S.shape}")
    print(f"  Effective rank (sv > 0.01):           {(sig > 0.01).sum()}")
    print(f"  tr(S^T S) [effective params]:         {np.trace(S.T @ S):.2f}")
    print(f"  Symmetry ||S - S^T|| / ||S||:         "
          f"{np.linalg.norm(S - S.T) / max(np.linalg.norm(S), 1e-10):.6f}")

    print(f"\n  Top 15 singular values:")
    for i in range(min(15, len(sig))):
        bar = "#" * int(sig[i] / max(sig[0], 1e-10) * 30)
        print(f"    {i + 1:>3}  {sig[i]:>10.4f}  {bar}")

    print(f"\n  Cumulative variance explained:")
    for k in [1, 2, 5, 10, 20, 50]:
        if k <= N:
            print(f"    k={k:>3}:  {energy[k - 1]:.4f}")

    return U, sig, Vt


# ---------------------------------------------------------------------------
# Train/predict helpers for sklearn
# ---------------------------------------------------------------------------

def _make_sklearn_reg(n_estimators=50, max_depth=3, learning_rate=0.1):
    """Factory for sklearn GBM regression trainer.

    Notes
    -----
    The default init estimator (mean of y) shifts by O(eps/N) under a
    single-label perturbation, which is negligible for finite differences.
    No custom init is needed for sklearn.
    """
    def train(X, y):
        m = GradientBoostingRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, random_state=42,
        )
        m.fit(X, y)
        return m
    return train


def _make_sklearn_clf(n_estimators=50, max_depth=3, learning_rate=0.1):
    """Factory for sklearn GBM classification trainer.

    Notes
    -----
    Same reasoning as regression: the default init (log-odds of class
    prior) shifts negligibly under single-label perturbation.
    """
    def train(X, y):
        m = GradientBoostingClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, random_state=42,
        )
        m.fit(X, y.astype(int))
        return m
    return train


def _predict_reg(model, X):
    return model.predict(X)


def _predict_clf_prob(model, X):
    return model.predict_proba(X)[:, 1]


def _predict_clf_logit(model, X):
    return model.decision_function(X)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    np.random.seed(42)
    N = 100
    D = 5

    X, y = make_classification(
        n_samples=N, n_features=D,
        n_informative=3, n_redundant=2,
        random_state=42,
    )

    print(f"Dataset: {N} samples, {D} features")
    print(f"Class balance: {y.mean():.2f}")

    train_reg = _make_sklearn_reg()
    train_clf = _make_sklearn_clf()

    # === 1. Regression smoother (exact) ===
    # Train GBM with squared loss on binary y in {0,1}.
    # This is a valid probability estimator and the smoother is exact.
    print("\n>>> Computing regression smoother (squared loss on binary y)...")
    t0 = time.time()
    S_reg, f_reg = compute_jacobian(X, y, train_reg, _predict_reg)
    print(f"    Done in {time.time() - t0:.1f}s")
    svd_summary(S_reg, "Regression (squared loss) — exact smoother", y, f_reg)

    y_pred_reg = (f_reg > 0.5).astype(int)
    print(f"\n  Train accuracy: {accuracy_score(y, y_pred_reg):.4f}")
    print(f"  R² (on binary y): {r2_score(y, f_reg):.4f}")

    # === 2. Classification Jacobian (probability scale) ===
    # Train GBM with cross-entropy loss. The Jacobian on the probability
    # scale captures sensitivity of P(Y=1|x) to label perturbations.
    print("\n>>> Computing classification Jacobian (probability scale)...")
    t0 = time.time()
    S_clf_prob, f_clf_prob = compute_jacobian(
        X, y, train_clf, _predict_clf_prob,
    )
    print(f"    Done in {time.time() - t0:.1f}s")
    svd_summary(S_clf_prob, "Classification (cross-entropy) — probability scale",
                y, f_clf_prob)

    # === 3. Classification Jacobian (logit scale) ===
    # The logit scale is more natural for boosting since the algorithm
    # operates on log-odds internally. The SVD on this scale identifies
    # directions the model amplifies most in log-odds space.
    print("\n>>> Computing classification Jacobian (logit scale)...")
    t0 = time.time()
    S_clf_logit, f_clf_logit = compute_jacobian(
        X, y, train_clf, _predict_clf_logit,
    )
    print(f"    Done in {time.time() - t0:.1f}s")
    svd_summary(S_clf_logit, "Classification (cross-entropy) — logit scale",
                y, f_clf_logit)

    y_pred_clf = (f_clf_prob > 0.5).astype(int)
    print(f"\n  Train accuracy: {accuracy_score(y, y_pred_clf):.4f}")

    # === 4. Side-by-side spectral decay ===
    _, sig_reg, _ = np.linalg.svd(S_reg, full_matrices=False)
    _, sig_prob, _ = np.linalg.svd(S_clf_prob, full_matrices=False)
    _, sig_logit, _ = np.linalg.svd(S_clf_logit, full_matrices=False)

    # Normalise each spectrum to [0, 1] for comparison
    sig_reg_n = sig_reg / sig_reg[0]
    sig_prob_n = sig_prob / sig_prob[0]
    sig_logit_n = sig_logit / sig_logit[0]

    print(f"\n{'=' * 60}")
    print(f"  Normalised spectral decay (top 20)")
    print(f"{'=' * 60}")
    header = f"  {'k':>3}  {'Reg(MSE)':>10}  {'Clf(prob)':>10}  {'Clf(logit)':>12}"
    print(header)
    print(f"  {'---':>3}  {'----------':>10}  {'----------':>10}  {'------------':>12}")
    for k in range(min(20, N)):
        print(f"  {k + 1:>3}  {sig_reg_n[k]:>10.4f}  "
              f"{sig_prob_n[k]:>10.4f}  {sig_logit_n[k]:>12.4f}")


if __name__ == "__main__":
    main()
