from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: GROUP PARAMETERS
# ==========================================

h = 25.0       # Water depth [m] (Table 2)
U = 1.5        # Current velocity [m/s] (Table 2)
rho = 1025.0   # Seawater density [kg/m3] (L1 slide 7)

# ==========================================
# STEP 2: READ MEASUREMENT FILES
# ==========================================

folder = Path(__file__).resolve().parent
files = sorted(folder.glob("Z_*.dat"))

if not files:
    raise FileNotFoundError("No measurement files found.")

z_values = []
tau_values = []

print("Check mean velocities (mean w should be ~0):")

for file in files:

    # Dimensionless height z/h (file name Z_23.3.dat -> z/h = 0.233)
    z_h = float(file.stem.split("_")[1]) / 100

    # Columns (README): 0 = time, 1 = u/U, 2 = w/U
    data = np.loadtxt(file, usecols=(1, 2))

    u = data[:, 0]
    w = data[:, 1]

    # ======================================
    # STEP 3: VELOCITY FLUCTUATIONS (Reynolds decomposition, L2)
    # ======================================

    u_prime = u - np.mean(u)
    w_prime = w - np.mean(w)

    print(f"z/h = {z_h:.3f}: mean u/U = {np.mean(u):.3f}, mean w/U = {np.mean(w):.4f}")

    # ======================================
    # STEP 4: REYNOLDS SHEAR STRESS
    # ======================================

    # tau_R = -rho <u'w'>; u and w are dimensionless (x U each) -> factor U^2
    tau_R = -rho * U**2 * np.mean(u_prime * w_prime)

    z_values.append(z_h)
    tau_values.append(tau_R)

z_values = np.array(z_values)
tau_values = np.array(tau_values)

# Sort by height
order = np.argsort(z_values)
z_values = z_values[order]
tau_values = tau_values[order]

# ==========================================
# STEP 5: SELECT POINTS FOR FIT
# ==========================================

z_min = 0.13   # = ks/h from method 1: exclude roughness layer (same criterion)
mask = z_values > z_min

z_fit = z_values[mask]
tau_fit = tau_values[mask]

print("\nPoints used for Reynolds stress fit:")
print(z_fit)
print(f"Number of points: {len(z_fit)}")

# ==========================================
# STEP 6: ONE-PARAMETER FIT (L2 slide 14)
# ==========================================

# Theory: tau(z) = tau_b * (1 - z/h)  -> only unknown is tau_b
# Least squares: tau_b = sum(tau_i * x_i) / sum(x_i^2), with x_i = 1 - z_i/h

x_fit = 1 - z_fit
tau_b = np.sum(tau_fit * x_fit) / np.sum(x_fit**2)

# Fitted line (tau = 0 at the water surface z = h)
z_line = np.linspace(0, 1, 300)
tau_line = tau_b * (1 - z_line)

# ==========================================
# STEP 7: R-SQUARED
# ==========================================

tau_predicted = tau_b * x_fit

ss_res = np.sum((tau_fit - tau_predicted)**2)
ss_tot = np.sum((tau_fit - np.mean(tau_fit))**2)

r_squared = 1 - ss_res / ss_tot

# ==========================================
# STEP 8: PRINT RESULTS
# ==========================================

print("\nMETHOD 2 - REYNOLDS SHEAR STRESS")
print("--------------------------------")

print("\nMeasured Reynolds shear stresses:")
for z, tau in zip(z_values, tau_values):
    print(f"z/h = {z:.3f}, tau_R = {tau:.4f} Pa")

print("\nOne-parameter fit tau = tau_b (1 - z/h):")
print(f"R-squared = {r_squared:.4f}")

print("\nBED SHEAR STRESS - METHOD 2")
print(f"tau_b = {tau_b:.4f} Pa")

# ==========================================
# STEP 9: PLOT
# ==========================================

plt.figure(figsize=(8, 7))

# Measurements used for fit
plt.scatter(
    tau_values[mask],
    z_values[mask] * h,
    color="blue",
    label="Measurements used for fit"
)

# Excluded measurements
plt.scatter(
    tau_values[~mask],
    z_values[~mask] * h,
    color="orange",
    marker="x",
    s=100,
    label="Excluded measurement"
)

# One-parameter fit
plt.plot(
    tau_line,
    z_line * h,
    color="red",
    linewidth=2,
    label=r"Fit $\tau = \tau_b(1 - z/h)$"
)

# Bed shear stress at z = 0
plt.scatter(
    tau_b,
    0,
    color="black",
    marker="x",
    s=120,
    label=f"Bed shear stress = {tau_b:.2f} Pa",
    zorder=5
)

plt.xlabel("Reynolds shear stress [Pa]")
plt.ylabel("Height above seabed [m]")
plt.title("Method 2 - Reynolds Shear Stress")

plt.legend()
plt.grid(True)
plt.xlim(left=0)
plt.ylim(0, h)

plt.savefig(folder / "method2_reynolds_stress.png", dpi=300)
plt.close()
# ==========================================
# STEP 10: COMPARISON OF BOTH METHODS
# (paste at the end of Q1_Reynolds_stress.py)
# ==========================================

tau_b_method1 = 19.70   # [Pa] result of log_fit.py (method 1)
k_s = 3.06              # [m]  roughness height from log_fit.py

plt.figure(figsize=(7, 6))

plt.scatter(tau_values[mask], z_values[mask] * h,
            color="blue", label=r"Measured $\tau_R$ (used)", zorder=3)
plt.scatter(tau_values[~mask], z_values[~mask] * h,
            color="orange", marker="x", s=80, label=r"Measured $\tau_R$ ($z<k_s$)", zorder=3)

z_line = np.linspace(0, 1, 100)
plt.plot(tau_b_method1 * (1 - z_line), z_line * h, color="green", linewidth=2,
         label=rf"Method 1: ${tau_b_method1:.2f}\,(1-z/h)$ Pa")
plt.plot(tau_b * (1 - z_line), z_line * h, color="red", linewidth=2,
         label=rf"Method 2: ${tau_b:.2f}\,(1-z/h)$ Pa")

plt.axhline(k_s, color="gray", linestyle="--", linewidth=1)
plt.text(18.2, k_s + 0.4, r"$z = k_s$", color="gray")

plt.xlabel("Shear stress [Pa]")
plt.ylabel("Height above seabed [m]")
plt.title("Comparison of both methods")
plt.grid(True)
plt.xlim(0, 21)
plt.ylim(0, h)
plt.legend(loc="upper right")
plt.tight_layout()

plt.savefig(folder / "method_comparison.png", dpi=300)
plt.close()