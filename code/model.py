import sys
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Airfoil Self-Noise dataset (UCI)
data = np.loadtxt("data/airfoil_self_noise.dat")
X, y = data[:, :5], data[:, 5]

# 2. Fixed 80/20 train-test split (test set untouched until final evaluation)
SEED = 42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

print(f"Dataset: Airfoil Self-Noise (UCI) | Total rows: {len(X)} (count)")
print(f"Train rows: {len(X_train)} (count) | Test rows: {len(X_test)} (count) | Seed: {SEED}")
print("-" * 70)

# Model 1: Linear Regression
lr = LinearRegression()
lr_cv = -cross_val_score(lr, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Model 2: k-Nearest Neighbours (scaling inside Pipeline, k tuned by 5-fold CV)
best_k, best_knn_mean, knn_cv = None, float("inf"), None
for k in [3, 5, 7, 9, 11, 15]:
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=k))])
    scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    if scores.mean() < best_knn_mean:
        best_knn_mean, best_k, knn_cv = scores.mean(), k, scores

knn = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=best_k))])
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# Model 3: Random Forest (max_depth tuned by 5-fold CV)
best_d, best_rf_mean, rf_cv = None, float("inf"), None
for d in [None, 10, 15, 20]:
    rf_cand = RandomForestRegressor(n_estimators=200, max_depth=d, random_state=SEED, n_jobs=-1)
    scores = -cross_val_score(rf_cand, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    if scores.mean() < best_rf_mean:
        best_rf_mean, best_d, rf_cv = scores.mean(), d, scores

rf = RandomForestRegressor(n_estimators=200, max_depth=best_d, random_state=SEED, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

results = [
    ("Linear Regression", "none", lr_cv, lr_pred),
    (f"k-NN (k={best_k})", f"n_neighbors={best_k}", knn_cv, knn_pred),
    (f"Random Forest (max_depth={best_d})", f"max_depth={best_d}, n_estimators=200", rf_cv, rf_pred),
]

test_maes = []
for name, hp, cv_scores, pred in results:
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)
    test_maes.append(mae)
    print(f"{name}")
    print(f"  Tuned hyperparameters: {hp}")
    print(f"  5-fold CV MAE (train): {cv_scores.mean():.3f} +- {cv_scores.std():.3f} dB")
    print(f"  Test MAE: {mae:.3f} dB | Test RMSE: {rmse:.3f} dB | Test R^2: {r2:.4f} (dimensionless)")

# Save comparison bar chart and print software versions
try:
    import matplotlib
    import matplotlib.pyplot as plt
    names = ["Linear\nRegression", f"k-NN\n(k={best_k})", f"Random Forest\n(depth={best_d})"]
    plt.figure(figsize=(6.5, 4))
    bars = plt.bar(names, test_maes, color=["#64748b", "#2563eb", "#16a34a"])
    plt.ylabel("Test MAE (dB)")
    plt.title("Airfoil Self-Noise — Test MAE Comparison (301 test rows)")
    for bar, val in zip(bars, test_maes):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f} dB", ha="center")
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    print("\nSaved figure: model_comparison.png")
    print(f"Versions: Python {sys.version.split()[0]}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}, Matplotlib {matplotlib.__version__}")
except ImportError:
    print("\nNote: matplotlib not installed; skipped saving model_comparison.png.")
    print(f"Versions: Python {sys.version.split()[0]}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}")
