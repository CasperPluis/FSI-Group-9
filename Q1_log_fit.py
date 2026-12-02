from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: GROUP PARAMETERS
# ==========================================

h = 25.0       # Water depth [m] (Table 2)
U = 1.5        # Current velocity [m/s] (Table 2)
rho = 1025.0   # Seawater density [kg/m3] (L1 slide 7)
kappa = 0.41   # Von Karman constant (L2 slide 13)

# ==========================================
# STEP 2: READ MEASUREMENT FILES
# ==========================================

folder = Path(__file__).resolve().parent
files = sorted(folder.glob("Z_*.dat"))

if not files:
    raise FileNotFoundError("No measurement files found.")

z_values = []
u_mean_values = []

for file in files:

    # Dimensionless height z/h (file name Z_27.4.dat -> z/h = 0.274)
    z_h = float(file.stem.split("_")[1]) / 100

    # Dimensionless horizontal velocity u/U (column 1; check column order!)
    u = np.loadtxt(file, usecols=1)

    # Time-averaged velocity
    u_mean = np.mean(u)

    z_values.append(z_h)
    u_mean_values.append(u_mean)

z_values = np.array(z_values)
u_mean_values = np.array(u_mean_values)

# Sort measurements by height
order = np.argsort(z_values)
z_values = z_values[order]
u_mean_values = u_mean_values[order]

# ==========================================
# STEP 3: CHOOSE FIT RANGE (semi-log plot + local slopes)
# ==========================================

# Log law (L2 slide 13): u = (u*/kappa) ln(z/z0)
# -> straight line when z is on a log axis, slope du/d(ln z) = u*/kappa

# --- Semi-log plot of ALL measurements ---
plt.figure(figsize=(7, 6))
plt.scatter(u_mean_values * U, z_values * h, color="blue")
plt.yscale("log")
plt.xlabel("Mean horizontal velocity [m/s]")
plt.ylabel("Height above seabed [m] (log scale)")
plt.title("Semi-log plot: where is the profile logarithmic?")
plt.grid(True, which="both")
plt.savefig(folder / "semilog.png", dpi=200)
plt.close()

# --- Local slope du/d(ln z) between consecutive points ---
# In the log region this should be approximately constant (= u*/kappa)
du = np.diff(u_mean_values * U)
dlnz = np.diff(np.log(z_values))
slopes = du / dlnz

print("\nLocal slope du/d(ln z):")
for i in range(len(slopes)):
    print(f"z = {z_values[i]*h:.2f} - {z_values[i+1]*h:.2f} m : slope = {slopes[i]:.3f} m/s")

# Fit range: z/h < 0.62 (z <= 15.4 m)
# Local slope roughly constant up to 15.4 m; clear drop above (end of log region)
z_min = 0.13
z_max = 0.62
mask = (z_values > z_min) & (z_values < z_max)

z_fit = z_values[mask]
u_fit = u_mean_values[mask]

print("\nPoints used for logarithmic fit:")
print(z_fit)
print(f"Number of points: {len(z_fit)}")

# ==========================================
# STEP 4: LOGARITHMIC REGRESSION
# ==========================================

# u/U = a * ln(z/h) + b
# with a = u*/(kappa U) and b = a * ln(h/z0)

a, b = np.polyfit(np.log(z_fit), u_fit, 1)

# Fitted curve within selected region
z_line = np.linspace(min(z_fit), z_max, 300)
u_line = a * np.log(z_line) + b

# ==========================================
# STEP 5: PHYSICAL PARAMETERS
# ==========================================

# Friction velocity [m/s]
u_star = a * kappa * U

# Roughness length z0 [m] (log-law parameter, not the physical roughness)
z0 = h * np.exp(-b / a)

# Roughness height ks [m] (L2 slide 13: z0 = ks/30)
k_s = 30 * z0

# Bed shear stress [Pa] (L2 slide 13: u* = sqrt(tau_b/rho))
tau_b = rho * u_star**2

# R-squared
u_predicted = a * np.log(z_fit) + b

ss_res = np.sum((u_fit - u_predicted)**2)
ss_tot = np.sum((u_fit - np.mean(u_fit))**2)

r_squared = 1 - ss_res / ss_tot

# ==========================================
# STEP 6: PRINT RESULTS
# ==========================================

print("\nMETHOD 1 - LOGARITHMIC VELOCITY PROFILE")
print("---------------------------------------")

print(f"Coefficient a = {a:.6f}")
print(f"Coefficient b = {b:.6f}")
print(f"R-squared = {r_squared:.4f}")

print(f"Friction velocity u* = {u_star:.6f} m/s")
print(f"Roughness length z0 = {z0:.6f} m")
print(f"Roughness height ks = {k_s:.3f} m")
print(f"Bed shear stress = {tau_b:.4f} Pa")

# ==========================================
# STEP 7: PLOT
# ==========================================

plt.figure(figsize=(8, 7))

# Measurements not used in fit
plt.scatter(
    u_mean_values[~mask] * U,
    z_values[~mask] * h,
    color="gray",
    label="Measurements not used"
)

# Measurements used in fit
plt.scatter(
    u_fit * U,
    z_fit * h,
    color="blue",
    label="Measurements used for fit",
    zorder=3
)

# Logarithmic fit
plt.plot(
    u_line * U,
    z_line * h,
    color="red",
    linewidth=2,
    label="Logarithmic fit"
)

plt.xlabel("Mean horizontal velocity [m/s]")
plt.ylabel("Height above seabed [m]")
plt.title("Method 1 - Logarithmic Velocity Profile")

plt.legend()
plt.grid(True)
plt.ylim(0, h)

plt.savefig(folder / "method1_log_fit.png", dpi=300)
plt.close()