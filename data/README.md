# Airfoil Self-Noise Dataset

- **Dataset:** Airfoil Self-Noise (NASA)
- **Source:** UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/291/airfoil+self+noise
- **Licence:** CC BY 4.0 (as listed on the UCI Machine Learning Repository)
- **File:** `data/airfoil_self_noise.dat`
- **Size:** 1,503 rows (count), 5 input features, 1 target, 0 missing values

## Columns and Units
1. Frequency — Hz
2. Angle of attack — degrees
3. Chord length — m
4. Free-stream velocity — m/s
5. Suction side displacement thickness — m
6. **Target:** Scaled sound pressure level — dB

## Split Used in `code/model.py`
- Training set: 1,202 rows (80%, seed = 42), used for 5-fold cross-validation and hyperparameter tuning.
- Test set: 301 rows (20%, seed = 42), evaluated once after all model choices were fixed.
