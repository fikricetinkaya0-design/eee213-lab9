from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# 1. Circuit & Diode Parameters (all defined in one place)
V_S = 5.0        # DC supply voltage (V)
R = 1000.0       # Series resistance (Ohm)
I_S = 1e-12      # Diode reverse saturation current (A)
n = 1.0          # Ideality factor (dimensionless)
V_T = 0.02585    # Thermal voltage at T = 300 K (V)


def f(v_d):
    """KCL residual f(V_D) = I_diode - I_resistor (Amperes)."""
    return I_S * (np.exp(v_d / (n * V_T)) - 1.0) - (V_S - v_d) / R


def df(v_d):
    """Hand-derived analytical derivative f'(V_D) (A/V)."""
    return (I_S / (n * V_T)) * np.exp(v_d / (n * V_T)) + 1.0 / R


# 2. Finite-Difference Derivative Check
v_check = 0.60
h = 1e-6
df_exact = df(v_check)
df_fd = (f(v_check + h) - f(v_check)) / h
fd_diff = abs(df_exact - df_fd)

print("=== FINITE-DIFFERENCE DERIVATIVE CHECK ===")
print(f"Test point V_D = {v_check:.2f} V, step h = {h:.1e} V")
print(f"Analytical f'(V_D)       = {df_exact:.8f} A/V")
print(f"Finite-difference approx = {df_fd:.8f} A/V")
print(f"Absolute difference      = {fd_diff:.3e} A/V")

# 3. Newton-Raphson Solver
tol = 1e-10
max_iter = 50
vd = 0.70  # Initial guess (V)

ks = [0]
res_list = [abs(f(vd))]

print("\n=== NEWTON-RAPHSON ITERATION TABLE ===")
print(f"{'k':>2} | {'V_D (V)':>12} | {'f(V_D) (A)':>13} | {'|delta V_D| (V)':>15}")
print("-" * 52)
print(f"{0:>2} | {vd:>12.8f} | {f(vd):>13.3e} | {'-':>15}")

for k in range(1, max_iter + 1):
    delta = -f(vd) / df(vd)
    vd = vd + delta
    res = f(vd)
    ks.append(k)
    res_list.append(abs(res))
    print(f"{k:>2} | {vd:>12.8f} | {res:>13.3e} | {abs(delta):>15.3e}")
    if abs(res) < tol and abs(delta) < tol:
        break

vd_newton = vd
id_newton = (V_S - vd_newton) / R
print("\nConverged operating point:")
print(f"V_D = {vd_newton:.8f} V")
print(f"I_D = {id_newton * 1000:.6f} mA ({id_newton:.8f} A)")

# 4. Independent Check: Bisection Method on [0.0, 1.0] V
a, b = 0.0, 1.0
fa = f(a)
bisect_iters = 0
while (b - a) / 2.0 > 1e-12:
    m = 0.5 * (a + b)
    if fa * f(m) <= 0:
        b = m
    else:
        a = m
        fa = f(a)
    bisect_iters += 1

vd_bisect = 0.5 * (a + b)
id_bisect = (V_S - vd_bisect) / R
diff_vd = abs(vd_newton - vd_bisect)
diff_id = abs(id_newton - id_bisect)
kvl_err = abs(V_S - vd_newton - id_newton * R)

print("\n=== INDEPENDENT CHECK (BISECTION) ===")
print(f"Bisection ({bisect_iters} iterations): V_D = {vd_bisect:.8f} V, I_D = {id_bisect * 1000:.6f} mA")
print(f"|V_D,Newton - V_D,Bisect| = {diff_vd:.3e} V")
print(f"|I_D,Newton - I_D,Bisect| = {diff_id:.3e} A")
print(f"KVL check |V_S - V_D - I_D*R| = {kvl_err:.3e} V")

# 5. Save Figure (numerical_convergence.png in repository root)
out_img = Path(__file__).resolve().parent.parent / "numerical_convergence.png"
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=160)

v_grid = np.linspace(0.0, 0.65, 400)
i_diode_ma = I_S * (np.exp(v_grid / (n * V_T)) - 1.0) * 1000.0
i_load_ma = (V_S - v_grid) / R * 1000.0
id_ma = id_newton * 1000.0

axes[0].plot(v_grid, i_diode_ma, color="#1d4ed8", linewidth=2.3, label="Shockley Diode Curve $I_D(V_D)$")
axes[0].plot(v_grid, i_load_ma, color="#0f766e", linewidth=2.1, linestyle="--", label="Resistor Load Line $(V_S - V_D)/R$")
axes[0].scatter([vd_newton], [id_ma], color="#dc2626", s=75, zorder=5,
                label=f"Operating Point Q ({vd_newton:.4f} V, {id_ma:.2f} mA)")
axes[0].set_xlim(0.0, 0.65)
axes[0].set_ylim(0.0, 10.5)
axes[0].set_title("Diode-Resistor Circuit Operating Point", fontweight="bold")
axes[0].set_xlabel("Diode Voltage $V_D$ (V)")
axes[0].set_ylabel("Current $I$ (mA)")
axes[0].legend(loc="upper left", fontsize=8.8)
axes[0].grid(True, linestyle="--", alpha=0.4)

axes[1].semilogy(ks, res_list, marker="o", linewidth=2.2, color="#1e293b", label="Residual $|f(V_D^{(k)})|$")
axes[1].axhline(tol, color="#b91c1c", linestyle="--", linewidth=1.6, label="Stopping tolerance ($10^{-10}$ A)")
axes[1].set_xlim(-0.4, 10.7)
axes[1].set_ylim(1e-20, 1e1)
axes[1].set_xticks(range(0, len(ks)))
axes[1].set_title("Newton-Raphson Convergence (Start $V_D^{(0)} = 0.7$ V)", fontweight="bold")
axes[1].set_xlabel("Iteration $k$")
axes[1].set_ylabel("Absolute Residual $|f(V_D)|$ (A, log scale)")
axes[1].legend(loc="lower left", fontsize=8.8)
axes[1].grid(True, which="major", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(out_img, bbox_inches="tight", facecolor="white")
print(f"\nSaved figure to: {out_img}")
