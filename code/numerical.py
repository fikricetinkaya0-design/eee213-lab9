import math
import matplotlib.pyplot as plt

# Circuit parameters (Diode-Resistor DC operating point)
V_S = 5.0        # Source voltage (V)
R = 1000.0       # Resistance (Ohm)
I_S = 1e-12      # Saturation current (A)
n = 1.0          # Ideality factor (dimensionless)
V_T = 0.02585    # Thermal voltage at T = 300 K (V)

def f(vd):
    return I_S * (math.exp(vd / (n * V_T)) - 1.0) - (V_S - vd) / R

def df(vd):
    return (I_S / (n * V_T)) * math.exp(vd / (n * V_T)) + 1.0 / R

v = 0.7
tol = 1e-12
max_iter = 50
history = []

print("=== Newton-Raphson Iteration Table (V0 = 0.7 V) ===")
print("iter | V_D (V)    | |f(V_D)| (A) | |dV_D| (V)")
for it in range(1, max_iter + 1):
    dv = -f(v) / df(v)
    v = v + dv
    res = abs(f(v))
    history.append((it, v, res, abs(dv)))
    print(f"{it:2d}   | {v:.8f} | {res:.3e}    | {abs(dv):.3e}")
    if res < tol and abs(dv) < tol:
        break

vd_nr = v
id_nr = (V_S - vd_nr) / R
print(f"\nConverged in {len(history)} iterations:")
print(f"V_D = {vd_nr:.8f} V")
print(f"I_D = {id_nr * 1000:.6f} mA ({id_nr:.9f} A)")

h = 1e-6
df_an = df(vd_nr)
df_cen = (f(vd_nr + h) - f(vd_nr - h)) / (2.0 * h)
df_fwd = (f(vd_nr + h) - f(vd_nr)) / h
print(f"\n=== Derivative Finite-Difference Check (h = {h:.0e} V) ===")
print(f"Analytic f'(V_D) = {df_an:.8f} A/V")
print(f"Central FD diff  = {abs(df_an - df_cen):.3e} A/V")
print(f"Forward FD diff  = {abs(df_an - df_fwd):.3e} A/V")

a, b = 0.0, 1.0
for k in range(1, 100):
    m = 0.5 * (a + b)
    if f(a) * f(m) <= 0:
        b = m
    else:
        a = m
    if (b - a) < 1e-12:
        break

vd_bis = 0.5 * (a + b)
id_bis = (V_S - vd_bis) / R
print("\n=== Independent Check: Bisection on [0.0 V, 1.0 V] ===")
print(f"Converged in {k} iterations: V_D = {vd_bis:.8f} V, I_D = {id_bis * 1000:.6f} mA")
print(f"|V_D_NR - V_D_Bis| = {abs(vd_nr - vd_bis):.3e} V")
print(f"|I_D_NR - I_D_Bis| = {abs(id_nr - id_bis) * 1000:.3e} mA")

iters = [row[0] for row in history]
residuals = [max(row[2], 1e-18) for row in history]
plt.figure(figsize=(6.5, 4))
plt.semilogy(iters, residuals, marker="o", color="#2563eb", linewidth=2)
plt.xlabel("Iteration (count)")
plt.ylabel("Residual |f(V_D)| (A)")
plt.title("Newton-Raphson Convergence — Diode-Resistor Circuit")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("numerical_convergence.png", dpi=150)
print("\nSaved figure: numerical_convergence.png")
