import csv
import sys
import numpy as np
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import train_test_split, KFold, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Electrical Grid Stability Simulated Data (UCI Dataset ID 471)
DATA_PATH = "data/Data_for_UCI_named.csv"
with open(DATA_PATH, newline="", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = list(reader)

col_idx = {name: i for i, name in enumerate(header)}

# Use the 11 independent predictive attributes (exclude derived p1 = |p2+p3+p4| and categorical label stabf)
feature_cols = [
    "tau1", "tau2", "tau3", "tau4",
    "p2", "p3", "p4",
    "g1", "g2", "g3", "g4",
]
feature_names = [
    "tau1 (s)", "tau2 (s)", "tau3 (s)", "tau4 (s)",
    "p2 (s^-2)", "p3 (s^-2)", "p4 (s^-2)",
    "g1 (s^-1)", "g2 (s^-1)", "g3 (s^-1)", "g4 (s^-1)",
]

X = np.array([[float(r[col_idx[c]]) for c in feature_cols] for r in rows], dtype=np.float64)
y = np.array([float(r[col_idx["stab"]]) for r in rows], dtype=np.float64)

# 2. Fixed 80/20 train-test split (test set untouched until model selection finishes)
SEED = 42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

print("=== EDA Summary ===")
print("Dataset: Electrical Grid Stability Simulated Data (UCI ID 471)")
print(f"Total rows: {len(X)} | Train: {len(X_train)} | Test: {len(X_test)} | Seed: {SEED}")
print(f"Predictive features used: {len(feature_cols)} (excluded derived p1 and target label stabf)")
print(f"Missing values: {int(np.isnan(X).sum() + np.isnan(y).sum())}")
print(f"Target (stab) range: {y.min():.6f} to {y.max():.6f} s^-1 (mean {y.mean():.6f} s^-1, std {y.std():.6f} s^-1)")
for i, fname in enumerate(feature_names):
    print(f"  {fname:10s}: min={X[:, i].min():.5f}, max={X[:, i].max():.5f}")

# 3. 5-fold CV Model Selection on Training Set Only (primary metric: MAE)
candidates = []

# Model 1: Dummy Baseline (mean)
dummy_pipe = Pipeline([("dummy", DummyRegressor(strategy="mean"))])
dummy_cv = -cross_val_score(dummy_pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
candidates.append(("Dummy (mean)", "Dummy\n(mean)", "strategy=mean", dummy_pipe, dummy_cv))

# Model 2: Linear Regression (StandardScaler in Pipeline)
lr_pipe = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
lr_cv = -cross_val_score(lr_pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
candidates.append(("Linear Regression", "Linear\nRegression", "none (StandardScaler)", lr_pipe, lr_cv))

# Model 3: Ridge Regression (StandardScaler + alpha tuning in Pipeline)
best_alpha, best_ridge_mean, ridge_cv = None, float("inf"), None
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
    scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    if scores.mean() < best_ridge_mean:
        best_ridge_mean, best_alpha, ridge_cv = scores.mean(), alpha, scores
ridge_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=best_alpha))])
candidates.append((f"Ridge (alpha={best_alpha})", f"Ridge\n(alpha={best_alpha})", f"alpha={best_alpha} (StandardScaler)", ridge_pipe, ridge_cv))

# Model 4: k-NN Regressor (StandardScaler + k tuning in Pipeline)
best_k, best_knn_mean, knn_cv = None, float("inf"), None
for k in [3, 5, 7, 9, 11, 15, 21]:
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=k, n_jobs=-1))])
    scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    if scores.mean() < best_knn_mean:
        best_knn_mean, best_k, knn_cv = scores.mean(), k, scores
knn_pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1))])
candidates.append((f"k-NN (k={best_k})", f"k-NN\n(k={best_k})", f"n_neighbors={best_k} (StandardScaler)", knn_pipe, knn_cv))

# Model 5: Random Forest Regressor (max_depth tuning in Pipeline)
best_rf_d, best_rf_mean, rf_cv = None, float("inf"), None
for d in [10, 15, 20, None]:
    pipe = Pipeline([("rf", RandomForestRegressor(n_estimators=200, max_depth=d, random_state=SEED, n_jobs=-1))])
    scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    if scores.mean() < best_rf_mean:
        best_rf_mean, best_rf_d, rf_cv = scores.mean(), d, scores
rf_pipe = Pipeline([("rf", RandomForestRegressor(n_estimators=200, max_depth=best_rf_d, random_state=SEED, n_jobs=-1))])
candidates.append((f"Random Forest (max_depth={best_rf_d})", f"Random Forest\n(depth={best_rf_d})", f"max_depth={best_rf_d}, n_estimators=200", rf_pipe, rf_cv))

# Model 6: HistGradientBoostingRegressor (max_depth & learning_rate tuning in Pipeline)
best_hgb_params, best_hgb_mean, hgb_cv = None, float("inf"), None
for d in [4, 6, 8, None]:
    for lr_rate in [0.05, 0.1, 0.2]:
        pipe = Pipeline([
            ("hgb", HistGradientBoostingRegressor(
                max_depth=d, learning_rate=lr_rate, max_iter=300, random_state=SEED
            ))
        ])
        scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        if scores.mean() < best_hgb_mean:
            best_hgb_mean, best_hgb_params, hgb_cv = scores.mean(), (d, lr_rate), scores
hgb_d, hgb_lr = best_hgb_params
hgb_pipe = Pipeline([
    ("hgb", HistGradientBoostingRegressor(
        max_depth=hgb_d, learning_rate=hgb_lr, max_iter=300, random_state=SEED
    ))
])
candidates.append((
    f"HistGradientBoosting (depth={hgb_d}, lr={hgb_lr})",
    f"HistGB\n(d={hgb_d}, lr={hgb_lr})",
    f"max_depth={hgb_d}, learning_rate={hgb_lr}, max_iter=300",
    hgb_pipe,
    hgb_cv,
))

# Select best model strictly by 5-fold CV MAE on training set
best_idx = int(np.argmin([c[4].mean() for c in candidates]))
best_name, best_short, best_hp, best_unfitted_pipe, best_cv = candidates[best_idx]

# 4. Final Refit on Full Training Set & Single Evaluation on Held-Out Test Set
print("\n=== Model Comparison (5-fold CV & Held-Out Test) ===")
test_maes = []
fitted_models = []
preds = []
for name, short_name, hp, pipe, cv_scores in candidates:
    fitted = clone(pipe).fit(X_train, y_train)
    pred = fitted.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)
    test_maes.append(mae)
    fitted_models.append(fitted)
    preds.append(pred)
    marker = " <-- CHOSEN (lowest CV MAE)" if name == best_name else ""
    print(f"{name} | {hp}{marker}")
    print(f"  CV MAE: {cv_scores.mean():.5f} +- {cv_scores.std():.5f} s^-1 | Test MAE: {mae:.5f} s^-1 | RMSE: {rmse:.5f} s^-1 | R^2: {r2:.4f}")

best_model = fitted_models[best_idx]
best_pred = preds[best_idx]
print(f"\nSelected best model (by 5-fold CV MAE): {best_name}")

# 5. Diagnostics for Selected Best Model
# Diagnostic 1: Learning Curve (5-fold CV on training set)
train_sizes, lc_train, lc_val = learning_curve(
    clone(best_unfitted_pipe),
    X_train, y_train, cv=cv, scoring="neg_mean_absolute_error",
    train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1,
)
lc_train_mae = -lc_train.mean(axis=1)
lc_val_mae = -lc_val.mean(axis=1)
print(f"\n=== Diagnostic 1: Learning Curve ({best_name}, 5-fold CV) ===")
for sz, tr, va in zip(train_sizes, lc_train_mae, lc_val_mae):
    print(f"  n_train={sz:4d} | Train MAE: {tr:.5f} s^-1 | Val MAE: {va:.5f} s^-1 | Gap: {va - tr:.5f} s^-1")

# Diagnostic 2: Residual Analysis (on 2,000 test rows)
residuals = y_test - best_pred
abs_res = np.abs(residuals)
print(f"\n=== Diagnostic 2: Residual Analysis ({best_name}, {len(y_test)} test rows) ===")
print(f"  Mean residual: {residuals.mean():.5f} s^-1 | Std: {residuals.std():.5f} s^-1")
print(f"  Median |res|: {np.median(abs_res):.5f} s^-1 | 95th pct |res|: {np.percentile(abs_res, 95):.5f} s^-1 | Max |res|: {abs_res.max():.5f} s^-1")

# Diagnostic 3: Permutation Importance (on test set, 20 repeats)
perm = permutation_importance(
    best_model, X_test, y_test, scoring="neg_mean_absolute_error",
    n_repeats=20, random_state=SEED, n_jobs=-1,
)
order = np.argsort(perm.importances_mean)[::-1]
print(f"\n=== Diagnostic 3: Permutation Importance ({best_name}, Test MAE increase in s^-1, 20 repeats) ===")
for idx in order:
    print(f"  {feature_names[idx]:10s}: {perm.importances_mean[idx]:+.5f} +- {perm.importances_std[idx]:.5f} s^-1")

# 6. Save 4 figures to repository root for model.html
plt.figure(figsize=(9, 4.5))
short_names = [c[1] for c in candidates]
colors = ["#94a3b8" if i != best_idx else "#16a34a" for i in range(len(candidates))]
for i in range(len(candidates)):
    if i != best_idx and i > 0:
        colors[i] = "#2563eb" if i >= 3 else "#64748b"
bars = plt.bar(short_names, test_maes, color=colors)
plt.ylim(0, max(test_maes) * 1.18)
plt.ylabel("Test MAE ($s^{-1}$)")
plt.title("Electrical Grid Stability — Test MAE Comparison (2,000 test rows)", fontsize=11)
for bar, val in zip(bars, test_maes):
    plt.text(bar.get_x() + bar.get_width() / 2, val + max(test_maes) * 0.02, f"{val:.4f}", ha="center", fontsize=9)
plt.grid(True, axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(7.2, 4.2))
plt.plot(train_sizes, lc_train_mae, "o-", label="Training MAE", color="#2563eb")
plt.plot(train_sizes, lc_val_mae, "s-", label="5-fold CV MAE", color="#dc2626")
plt.xlabel("Training set size (rows)")
plt.ylabel("MAE ($s^{-1}$)")
plt.title("Learning Curve — HistGradientBoosting (5-fold CV)", fontsize=11)
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(7.2, 4.2))
plt.scatter(best_pred, residuals, alpha=0.35, s=16, edgecolors="none", color="#2563eb")
plt.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.5)
plt.xlabel("Predicted Stability Root, stab ($s^{-1}$)")
plt.ylabel("Residual: Actual - Predicted ($s^{-1}$)")
plt.title("Residual Analysis — HistGradientBoosting (2,000 test rows)", fontsize=11)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("residuals.png", dpi=150, bbox_inches="tight")
plt.close()

order_asc = np.argsort(perm.importances_mean)
plt.figure(figsize=(7.6, 4.8))
plt.barh(
    [feature_names[i] for i in order_asc],
    perm.importances_mean[order_asc],
    xerr=perm.importances_std[order_asc],
    color="#16a34a",
)
plt.xlabel("Increase in Test MAE when Feature Permuted ($s^{-1}$)")
plt.title("Permutation Importance — HistGradientBoosting (20 repeats)", fontsize=11)
plt.grid(True, axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("permutation_importance.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nSaved figures: model_comparison.png, learning_curve.png, residuals.png, permutation_importance.png")
print(f"Versions: Python {sys.version.split()[0]}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}, Matplotlib {matplotlib.__version__}")
