# Electrical Grid Stability Simulated Data

- **Dataset:** Electrical Grid Stability Simulated Data
- **Creator / Donor:** Vadim Arzamasov (Karlsruhe Institute of Technology, 2018)
- **Source:** UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data
- **DOI:** https://doi.org/10.24432/C5PG66
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **File:** `data/Data_for_UCI_named.csv`
- **Size:** 10,000 rows (count), 11 independent predictive features (+ 1 derived feature `p1` and 1 categorical target `stabf` excluded from regression inputs), 1 continuous regression target (`stab`), 0 missing values

## Physical Context
Local stability analysis of a 4-node star electrical grid (one central electricity producer and three consumers) implementing the Decentral Smart Grid Control (DSGC) concept, with fixed simulation constants: averaging time $T = 2\text{ s}$, coupling strength $K = 8\text{ s}^{-2}$, and damping $\alpha = 0.1\text{ s}^{-1}$.

## Columns and Units
1. `tau1` — Reaction time of electricity producer — s (range: [0.5, 10] s)
2. `tau2`, `tau3`, `tau4` — Reaction times of consumers 2, 3, and 4 — s (range: [0.5, 10] s)
3. `p1` — Nominal power produced by the central producer — $\text{s}^{-2}$ (derived: $p_1 = |p_2 + p_3 + p_4|$; excluded from regression inputs to prevent exact multicollinearity)
4. `p2`, `p3`, `p4` — Nominal power consumed by consumers 2, 3, and 4 — $\text{s}^{-2}$ (range: [-2.0, -0.5] $\text{s}^{-2}$)
5. `g1` — Price elasticity coefficient ($\gamma$) of electricity producer — $\text{s}^{-1}$ (range: [0.05, 1.0] $\text{s}^{-1}$)
6. `g2`, `g3`, `g4` — Price elasticity coefficients ($\gamma$) of consumers 2, 3, and 4 — $\text{s}^{-1}$ (range: [0.05, 1.0] $\text{s}^{-1}$)
7. **`stab` (Regression Target):** Maximal real part of the characteristic equation root — $\text{s}^{-1}$ (negative = linearly stable, positive = linearly unstable)
8. `stabf` — Categorical stability label (`stable` / `unstable`, directly thresholded from `stab`; excluded from inputs to prevent target leakage)

## Split Used in `code/model.py`
- Training set: 8,000 rows (80%, seed = 42), used for 5-fold cross-validation (`shuffle=True`, seed = 42), hyperparameter tuning, and model selection.
- Test set: 2,000 rows (20%, seed = 42), held out and evaluated once after all model and hyperparameter choices were fixed.
