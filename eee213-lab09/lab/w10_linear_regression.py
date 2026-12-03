from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error

csv_path = Path(__file__).resolve().parent.parent / "data" / "ccpp.csv"
data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)

split = int(0.8 * len(data))
X_train, y_train = data[:split, :4], data[:split, 4]
X_test, y_test = data[split:, :4], data[split:, 4]

# Form 3.3 icin 5-fold Cross-Validation
cv = KFold(n_splits=5, shuffle=True, random_state=42)
scores = -cross_val_score(LinearRegression(), X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
print(f"5-fold CV MAE: {scores.mean():.2f} ± {scores.std():.2f} MW")

# Saglama: Test MAE 3.66 MW cikmali
model = LinearRegression().fit(X_train, y_train)
test_mae = mean_absolute_error(y_test, model.predict(X_test))
print(f"Test MAE: {test_mae:.2f} MW")
