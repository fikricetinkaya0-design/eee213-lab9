import sys
import numpy as np
import sklearn
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Airfoil Self-Noise dataset (UCI)
data = np.loadtxt("data/airfoil_self_noise.dat")
X, y = data[:, :5], data[:, 5]
feature_names = [
    "Frequency (Hz)",
    "Angle of attack (deg)",
    "Chord length (m)",
    "Velocity (m/s)",
    "Displacement thickness (m)",
]

# 2. Fixed 80/20 train-test split (test set untouched until final evaluation)
SEED = 42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

print("=== EDA Summary ===")
print(f"Total rows: {len(X)} (count) | Train: {len(X_train)} (count) | Test: {len(X_test)} (count) | Seed: {SEED}")
print(f"Missing values: {int(np.isnan(X).sum() + np.isnan(y).sum())} (count)")
print(f"Target range: {y.min():.2f} to {y.max():.2f} dB (mean {y.mean():.2f} dB, std {y.std():.2f} dB)")
for i, fname in enumerate(feature_names):
    print(f"  {fname}: min={X[:, i].min():.5g}, max={X[:, i].max():.5g}")

# Model 0: Dummy Baseline (in Pipeline)
dummy = Pipeline([("dummy", DummyRegressor(strategy="mean"))])
dummy_cv = -cross_val_score(dummy, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)

# Model 1: Linear Regression (in Pipeline)
lr = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
lr_cv = -cross_val_score(lr, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Model 2: k-NN (in Pipeline, k tuned by 5-fold CV)
best_k, best_knn_mean, knn_cv = None, float("inf"), None
for k in [3, 5, 7, 9, 11, 15]:
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=k))])
    scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    if scores.mean() < best_knn_mean:
        best_knn_mean, best_k, knn_cv = scores.mean(), k, scores

knn = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=best_k))])
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# Model 3: Random Forest (in Pipeline, max_depth tuned by 5-fold CV)
best_d, best_rf_mean, rf_cv = None, float("inf"), None
for d in [None, 10, 15, 20]:
    pipe = Pipeline([("rf", RandomForestRegressor(n_estimators=200, max_depth=d, random_state=SEED, n_jobs=-1))])
    scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    if scores.mean() < best_rf_mean:
        best_rf_mean, best_d, rf_cv = scores.mean(), d, scores

rf = Pipeline([("rf", RandomForestRegressor(n_estimators=200, max_depth=best_d, random_state=SEED, n_jobs=-1))])
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

results = [
    ("Dummy (mean)", "strategy=mean", dummy_cv, dummy_pred),
    ("Linear Regression", "none (StandardScaler)", lr_cv, lr_pred),
    (f"k-NN (k={best_k})", f"n_neighbors={best_k}", knn_cv, knn_pred),
    (f"Random Forest (max_depth={best_d})", f"max_depth={best_d}, n_estimators=200", rf_cv, rf_pred),
]

print("\n=== Model Comparison (5-fold CV & Test) ===")
test_maes = []
for name, hp, cv_scores, pred in results:
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)
    test_maes.append(mae)
    print(f"{name} | {hp}")
    print(f"  CV MAE: {cv_scores.mean():.3f} +- {cv_scores.std():.3f} dB | Test MAE: {mae:.3f} dB | RMSE: {rmse:.3f} dB | R^2: {r2:.4f}")

# Diagnostic 1: Learning Curve (Random Forest, 5-fold CV on train set)
train_sizes, lc_train, lc_val = learning_curve(
    Pipeline([("rf", RandomForestRegressor(n_estimators=200, max_depth=best_d, random_state=SEED, n_jobs=-1))]),
    X_train, y_train, cv=cv, scoring="neg_mean_absolute_error",
    train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1,
)
lc_train_mae = -lc_train.mean(axis=1)
lc_val_mae = -lc_val.mean(axis=1)
print("\n=== Diagnostic 1: Learning Curve (Random Forest, 5-fold CV) ===")
for sz, tr, va in zip(train_sizes, lc_train_mae, lc_val_mae):
    print(f"  n_train={sz:4d} | Train MAE: {tr:.3f} dB | Val MAE: {va:.3f} dB | Gap: {va - tr:.3f} dB")

# Diagnostic 2: Residual Analysis (Random Forest on test set)
residuals = y_test - rf_pred
abs_res = np.abs(residuals)
print("\n=== Diagnostic 2: Residual Analysis (Random Forest, 301 test rows) ===")
print(f"  Mean residual: {residuals.mean():.3f} dB | Std: {residuals.std():.3f} dB")
print(f"  Median |res|: {np.median(abs_res):.3f} dB | 95th pct |res|: {np.percentile(abs_res, 95):.3f} dB | Max |res|: {abs_res.max():.3f} dB")

# Diagnostic 3: Permutation Importance (Random Forest on test set, 20 repeats)
perm = permutation_importance(
    rf, X_test, y_test, scoring="neg_mean_absolute_error",
    n_repeats=20, random_state=SEED, n_jobs=-1,
)
order = np.argsort(perm.importances_mean)[::-1]
print("\n=== Diagnostic 3: Permutation Importance (Test MAE increase in dB, 20 repeats) ===")
for idx in order:
    print(f"  {feature_names[idx]}: +{perm.importances_mean[idx]:.3f} +- {perm.importances_std[idx]:.3f} dB")

# Save 4 figures for model.html
plt.figure(figsize=(7, 4))
names = ["Dummy\n(mean)", "Linear\nRegression", f"k-NN\n(k={best_k})", f"Random Forest\n(depth={best_d})"]
bars = plt.bar(names, test_maes, color=["#94a3b8", "#64748b", "#2563eb", "#16a34a"])
plt.ylim(0, max(test_maes) * 1.15)
plt.ylabel("Test MAE (dB)")
plt.title("Airfoil Self-Noise — Test MAE Comparison (301 test rows)")
for bar, val in zip(bars, test_maes):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 0.1, f"{val:.2f} dB", ha="center")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.close()

plt.figure(figsize=(6.5, 4))
plt.plot(train_sizes, lc_train_mae, "o-", label="Training MAE", color="#2563eb")
plt.plot(train_sizes, lc_val_mae, "s-", label="5-fold CV MAE", color="#dc2626")
plt.xlabel("Training set size (rows)")
plt.ylabel("MAE (dB)")
plt.title("Learning Curve — Random Forest (5-fold CV)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=150)
plt.close()

plt.figure(figsize=(6.5, 4))
plt.scatter(rf_pred, residuals, alpha=0.6, edgecolors="k", linewidths=0.4, color="#2563eb")
plt.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.5)
plt.xlabel("Predicted Sound Pressure Level (dB)")
plt.ylabel("Residual: Actual - Predicted (dB)")
plt.title("Residual Analysis — Random Forest (301 test rows)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("residuals.png", dpi=150)
plt.close()

order_asc = np.argsort(perm.importances_mean)
plt.figure(figsize=(7.5, 4))
plt.barh([feature_names[i] for i in order_asc], perm.importances_mean[order_asc], xerr=perm.importances_std[order_asc], color="#16a34a")
plt.xlabel("Increase in Test MAE when Feature Permuted (dB)")
plt.title("Permutation Importance — Random Forest (20 repeats)")
plt.grid(True, axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("permutation_importance.png", dpi=150)
plt.close()

print("\nSaved figures: model_comparison.png, learning_curve.png, residuals.png, permutation_importance.png")
print(f"Versions: Python {sys.version.split()[0]}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}, Matplotlib {matplotlib.__version__}")
