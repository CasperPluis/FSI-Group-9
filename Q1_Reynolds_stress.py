from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

# Legend of the comments:
#   [SLIDE]   equation or statement taken directly from the slides (slide number given)
#   [DERIVED] mathematical step derived from a slide equation
#   [DATA]    decision based on the measurement data (not from the slides)

# ==========================================
# STEP 1: GROUP PARAMETERS
# ==========================================

h = 25.0       # Water depth [m] (assignment, Table 2)
U = 1.5        # Current velocity [m/s] (assignment, Table 2)
rho = 1025.0   # Seawater density [kg/m3] (assignment, Table 4; [SLIDE L1 s7])
nu = 1.05e-6   # Kinematic viscosity seawater at 20 C [m2/s] [SLIDE L1 s7]
nu_cold = 1.35e-6   # Same at 10 C [m2/s] [SLIDE L1 s7]; the water temperature is not given, so STEP 10 checks that nothing changes
kappa = 0.41   # Von Karman constant [SLIDE L2 s13, WS1 s7] (only used in the viscous check, STEP 6b)

# Result of method 1, written by Q1_log_fit.py (run that script first)
result_file = Path(__file__).resolve().parent / "method1_result.json"
if not result_file.exists():
    raise FileNotFoundError("Run Q1_log_fit.py first (it writes method1_result.json).")
with open(result_file) as f:
    m1 = json.load(f)
tau_1 = m1["tau_b"]
u_star_1 = m1["u_star"]

# ==========================================
# STEP 2: READ MEASUREMENT FILES
# ==========================================

folder = Path(__file__).resolve().parent
files = sorted(folder.glob("Z_*.dat"))

if not files:
    raise FileNotFoundError("No measurement files found.")

z_values = []
tau_values = []
u_mean_values = []
w_mean_values = []

for file in files:

    # Dimensionless height z/h (file name Z_23.3.dat -> z/h = 0.233)
    z_h = float(file.stem.split("_")[1]) / 100

    # Columns (README): 0 = time, 1 = u/U, 2 = w/U
    data = np.loadtxt(file, usecols=(1, 2))

    u = data[:, 0]
    w = data[:, 1]

    # ======================================
    # STEP 3: VELOCITY FLUCTUATIONS
    # [SLIDE L2 s23] Reynolds decomposition u = mean + u'
    # [SLIDE WS1 s9] mean = time average
    # ======================================

    u_prime = u - np.mean(u)
    w_prime = w - np.mean(w)

    # ======================================
    # STEP 4: REYNOLDS SHEAR STRESS
    # ======================================

    # [SLIDE L2 s24] Reynolds shear stress tau_R = -rho <u'w'>
    #   (WS1 s9 writes tau = rho <u'w'>, without the minus sign: same size, opposite sign)
    # [DERIVED] u and w are dimensionless (u/U, w/U) -> factor U^2 gives Pa
    # [SLIDE L2 s25] u'w' < 0 in a boundary layer, so tau_R > 0
    tau_R = -rho * U**2 * np.mean(u_prime * w_prime)

    z_values.append(z_h)
    tau_values.append(tau_R)
    u_mean_values.append(np.mean(u))
    w_mean_values.append(np.mean(w))

z_values = np.array(z_values)
tau_values = np.array(tau_values)
u_mean_values = np.array(u_mean_values)
w_mean_values = np.array(w_mean_values)

# Sort by height
order = np.argsort(z_values)
z_values = z_values[order]
tau_values = tau_values[order]
u_mean_values = u_mean_values[order]
w_mean_values = w_mean_values[order]

print("Check mean velocities:")
for z_h, u_m, w_m in zip(z_values, u_mean_values, w_mean_values):
    print(f"z/h = {z_h:.3f}: mean u/U = {u_m:.3f}, mean w/U = {w_m:.1e}")

if not np.all((z_values > 0) & (z_values < 1)):
    raise ValueError("z/h must lie between 0 and 1: check the file names (Z_<z/h in %>.dat).")

# [DERIVED] Continuity (L2 s24): d(u mean)/dx + d(w mean)/dz = 0. In steady UNIFORM flow
# d(u mean)/dx = 0, so w mean = 0 at every height (w mean = 0 at the bed). A small w mean is
# consistent with uniform flow, but it does not prove it (only one vertical is measured).
w_max = np.max(np.abs(w_mean_values))
print(f"largest |mean w/U| over the heights: {w_max:.1e}")

# ==========================================
# STEP 5: THEORY - TOTAL SHEAR STRESS VERSUS REYNOLDS SHEAR STRESS
# ==========================================

# Two different quantities (do not mix them up):
#   - total shear stress  tau(z) = mu du/dz - rho <u'w'>   (viscous part + Reynolds part)
#   - Reynolds shear stress  tau_R = -rho <u'w'>            (only the turbulent part)
#     This is the only part that is MEASURED here (u and w fluctuations).
#
# [SLIDE L2 s14, s25] For STEADY UNIFORM open-channel flow the total shear stress is linear:
#       tau(z) = tau_b (1 - z/h)
# [SLIDE WS1 s6] Whether the flow is uniform is a question, not a given: the slide lists
# "unobstructed flow" and "uniform flow?" as separate items. Uniform flow is therefore an
# ASSUMPTION of this method; it cannot be checked with these measurements (only one vertical).
# [SLIDE L2 s24] Outside the viscous sublayer the viscous term mu du/dz is negligible, so
#       tau_R = tau_b (1 - z/h)   (only unknown: tau_b)
# STEP 6b checks whether the lowest measurement is outside the viscous sublayer.

# ==========================================
# STEP 6: ONE-PARAMETER FIT (L2 s14, s25)
# ==========================================

# Least squares: minimise sum (tau_i - tau_b x_i)^2
#   -> tau_b = sum(tau_i * x_i) / sum(x_i^2), with x_i = 1 - z_i/h   [DERIVED]

def fit_tau_b(z_sel, tau_sel):
    """One-parameter least-squares fit tau = tau_b (1 - z/h); returns tau_b and R-squared
    (R-squared = 1 - SS_residual / SS_total, with SS_total around the mean of the measured tau_R)."""
    x = 1 - z_sel
    tau_b_sel = np.sum(tau_sel * x) / np.sum(x**2)
    res = tau_sel - tau_b_sel * x
    r2 = 1 - np.sum(res**2) / np.sum((tau_sel - np.mean(tau_sel))**2)
    return tau_b_sel, r2

# [DATA] Baseline: ALL measurements. A point is only left out if there is a physical or
# measurement-based reason (STEP 6b); a deviation from the theoretical line alone is no reason.
low = z_values == z_values.min()                    # lowest measurement

tau_b, r_squared = fit_tau_b(z_values, tau_values)                 # fit 1: all points (baseline)
tau_b_nolow, r_squared_nolow = fit_tau_b(z_values[~low], tau_values[~low])  # fit 2: without lowest
u_star_2 = np.sqrt(tau_b / rho)                     # [SLIDE L2 s13] u* = sqrt(tau_b/rho)
u_star_2_nolow = np.sqrt(tau_b_nolow / rho)

# Effect of the lowest measurement on tau_b
d_tau = tau_b_nolow - tau_b

# Residuals of both fits (measured - fitted) for every height
res_1 = tau_values - tau_b * (1 - z_values)
res_2 = tau_values - tau_b_nolow * (1 - z_values)

# ==========================================
# STEP 6b: THE LOWEST MEASUREMENT
# ==========================================

# [DATA] How far does the lowest point lie from the line fitted through the other points?
x_other = 1 - z_values[~low]
res_other = tau_values[~low] - tau_b_nolow * x_other
# Scatter of the other points around their line: residual standard error
# (n - 1 degrees of freedom, because one parameter was fitted)
sigma_other = np.sqrt(np.sum(res_other**2) / (len(res_other) - 1))
# A scatter of (almost) exactly zero (only possible for synthetic data) makes "residual / scatter" meaningless
sigma_ok = sigma_other > 1e-9 * np.max(np.abs(tau_values))
tau_low_pred = tau_b_nolow * (1 - z_values[low][0])  # line value at the lowest height
res_low = tau_values[low][0] - tau_low_pred          # residual of the lowest point

# [SLIDE L2 s13] Wall units z+ = z u*/nu; viscous sublayer z+ < 5 (buffer 5 - 30)
# Same u* as in Q1_log_fit.py (method 1, from the log law)
z_low_m = z_values[low][0] * h
z_plus_low = z_low_m * u_star_1 / nu

# [DERIVED] Viscous stress at the lowest point, using the log-law slope du/dz = u*/(kappa z)
# [SLIDE L2 s13] compared with the total stress there (L2 s24: viscous term negligible if small)
tau_visc_low = rho * nu * u_star_1 / (kappa * z_low_m)
tau_tot_low = tau_b * (1 - z_values[low][0])

print("\nLOWEST MEASUREMENT (z/h = {:.3f}, z = {:.2f} m)".format(z_values[low][0], z_low_m))
print(f"  measured tau_R                 = {tau_values[low][0]:.2f} Pa")
print(f"  line through the other points  = {tau_low_pred:.2f} Pa")
if sigma_ok:
    print(f"  residual                       = {res_low:.2f} Pa  "
          f"({abs(res_low) / sigma_other:.1f} x the scatter of the other points, sigma = {sigma_other:.2f} Pa)")
else:
    print(f"  residual                       = {res_low:.2f} Pa  (the other points lie exactly on their line)")
print(f"  z+ = {z_plus_low:.2e}  (viscous sublayer: z+ < 5)  -> outside the viscous sublayer: {bool(z_plus_low > 5)}")
print(f"  viscous stress estimate        = {tau_visc_low:.1e} Pa  ({100 * tau_visc_low / tau_tot_low:.4f}% of the total stress)")
if z_plus_low > 5 and tau_visc_low < 0.01 * tau_tot_low:
    print("  -> neither the viscous sublayer nor the viscous stress explains the low value.")
else:
    print("  -> the lowest point lies in the viscous sublayer / the viscous stress is not negligible there.")
print("  -> the slides and the measurements do not show the cause of the deviation: the point is NOT")
print("     classified as an outlier, and the result is reported with and without it.")

# ==========================================
# STEP 7: PRINT RESULTS
# ==========================================

print("\nMETHOD 2 - REYNOLDS SHEAR STRESS")
print("--------------------------------")

print("\nMeasured Reynolds shear stresses and residuals (measured - fit):")
print("  z/h      tau_R [Pa]   fit 1 [Pa]   fit 2 [Pa]")
for z, tau, d1, d2 in zip(z_values, tau_values, res_1, res_2):
    print(f"  {z:.3f}    {tau:8.4f}     {d1:+8.3f}     {d2:+8.3f}")

print(f"\nFit 1 (baseline): all {len(z_values)} points")
print(f"  tau_b = {tau_b:.4f} Pa   (u* = {u_star_2:.4f} m/s)   R-squared = {r_squared:.4f}")
print(f"Fit 2: without the lowest point ({int((~low).sum())} points)")
print(f"  tau_b = {tau_b_nolow:.4f} Pa   (u* = {u_star_2_nolow:.4f} m/s)   R-squared = {r_squared_nolow:.4f}")
print(f"Effect of the lowest point: tau_b changes by {d_tau:.2f} Pa "
      f"({100 * d_tau / tau_b:.1f}% of fit 1)")

# ==========================================
# STEP 8: PLOT METHOD 2 (both fits)
# ==========================================

z_line = np.linspace(0, 1, 300)

fig, ax = plt.subplots(figsize=(8, 7))

# Measurements (all points; lowest point marked separately)
ax.scatter(tau_values[~low], z_values[~low] * h, color="blue",
           label=f"Measured Reynolds stress (other {int((~low).sum())} points)", zorder=3)
ax.scatter(tau_values[low], z_values[low] * h, color="blue", marker="D", s=60,
           edgecolor="black", label=f"Lowest measurement (z/h = {z_values[low][0]:.3f})", zorder=4)

# Fit 1: all points (baseline)
ax.plot(tau_b * (1 - z_line), z_line * h, color="red", linewidth=2,
        label=rf"Fit, all {len(z_values)} points: $\tau_b$ = {tau_b:.2f} Pa")

# Fit 2: without the lowest point
ax.plot(tau_b_nolow * (1 - z_line), z_line * h, color="red", linewidth=2, linestyle="--",
        label=rf"Fit without lowest point: $\tau_b$ = {tau_b_nolow:.2f} Pa")

# Bed shear stress at z = 0 for both fits
ax.scatter(tau_b, 0, color="red", marker="x", s=120, zorder=5, clip_on=False)
ax.scatter(tau_b_nolow, 0, color="red", marker="+", s=140, zorder=5, clip_on=False)

ax.set_xlabel("Reynolds shear stress [Pa]")
ax.set_ylabel("Height above seabed [m]")
ax.set_title("Method 2 - Reynolds Shear Stress")

# Limits: never hide a measurement (negative stresses would stay visible)
x_left = min(0.0, 1.05 * tau_values.min())
ax.set_xlim(left=x_left)
ax.set_ylim(0, h)
ax.legend(loc="upper right")
ax.grid(True)

# Check: no measurement lies outside the plot limits
x_lo, x_hi = ax.get_xlim()
y_lo, y_hi = ax.get_ylim()
assert np.all((tau_values >= x_lo) & (tau_values <= x_hi)), "a measurement lies outside the x-limits"
assert np.all((z_values * h >= y_lo) & (z_values * h <= y_hi)), "a measurement lies outside the y-limits"

fig.savefig(folder / "method2_reynolds_stress.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ==========================================
# STEP 9: COMPARISON OF BOTH METHODS (Q1c)
# ==========================================

def compare(name_a, tau_a, name_b, tau_b_other):
    d = tau_a - tau_b_other
    print(f"{name_a} - {name_b}: {d:+.2f} Pa  "
          f"({100 * abs(d) / tau_a:.1f}% of {name_a}, {100 * abs(d) / tau_b_other:.1f}% of {name_b})")

print("\nCOMPARISON OF THE METHODS")
print("-------------------------")
print(f"Method 1  (log fit, z/h < {m1['z_max']}, {m1['n']} points):  tau_b = {tau_1:.2f} Pa")
print(f"Method 2a (Reynolds stress, all {len(z_values)} points):    tau_b = {tau_b:.2f} Pa")
print(f"Method 2b (Reynolds stress, without lowest):  tau_b = {tau_b_nolow:.2f} Pa")
print()
compare("Method 1", tau_1, "Method 2a", tau_b)
compare("Method 1", tau_1, "Method 2b", tau_b_nolow)
compare("Method 2b", tau_b_nolow, "Method 2a", tau_b)
print(f"\nFor reference: method 1 with all {len(z_values)} points = {m1['tau_all']:.2f} Pa; "
      f"upper limits 0.3 - 0.7 give {m1['tau_min']:.2f} - {m1['tau_max']:.2f} Pa")

# Comparison figure: measurements (points) are separated from the theoretical total
# shear stress profiles tau_b (1 - z/h) (lines), which are extrapolated to z = 0.
fig, ax = plt.subplots(figsize=(7, 6))

ax.scatter(tau_values[~low], z_values[~low] * h, color="blue",
           label=r"Measured $\tau_R = -\rho\langle u'w'\rangle$", zorder=3)
ax.scatter(tau_values[low], z_values[low] * h, color="blue", marker="D", s=50,
           edgecolor="black", label=r"Measured $\tau_R$, lowest point", zorder=4)

ax.plot(tau_1 * (1 - z_line), z_line * h, color="green", linewidth=2,
        label=rf"Total stress, method 1 (log fit): $\tau_b$ = {tau_1:.2f} Pa")
ax.plot(tau_b * (1 - z_line), z_line * h, color="red", linewidth=2,
        label=rf"Total stress, method 2 (all points): $\tau_b$ = {tau_b:.2f} Pa")
ax.plot(tau_b_nolow * (1 - z_line), z_line * h, color="red", linewidth=2, linestyle="--",
        label=rf"Total stress, method 2 (without lowest): $\tau_b$ = {tau_b_nolow:.2f} Pa")

# Bed shear stress at z = 0 (end of each line)
ax.scatter(tau_1, 0, color="green", marker="x", s=100, zorder=5, clip_on=False)
ax.scatter(tau_b, 0, color="red", marker="x", s=100, zorder=5, clip_on=False)
ax.scatter(tau_b_nolow, 0, color="red", marker="+", s=120, zorder=5, clip_on=False)

ax.set_xlabel("Shear stress [Pa]")
ax.set_ylabel("Height above seabed [m]")
ax.set_title("Comparison: measured Reynolds stress vs total stress profiles")
ax.grid(True)

x_right = 1.05 * max(tau_1, tau_b, tau_b_nolow, tau_values.max())
ax.set_xlim(min(0.0, 1.05 * tau_values.min()), x_right)
ax.set_ylim(0, h)
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()

# Check: no measurement lies outside the plot limits
x_lo, x_hi = ax.get_xlim()
y_lo, y_hi = ax.get_ylim()
assert np.all((tau_values >= x_lo) & (tau_values <= x_hi)), "a measurement lies outside the x-limits"
assert np.all((z_values * h >= y_lo) & (z_values * h <= y_hi)), "a measurement lies outside the y-limits"
print("\nPlot limits checked: all measurements are inside the figures.")

fig.savefig(folder / "method_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Sensitivity of method 1 to kappa: tau_b,1 is proportional to kappa^2 ([DERIVED] from u* = kappa a U),
# so method 1 would equal method 2 for kappa_eq = kappa * sqrt(tau_b,2 / tau_b,1).
# This only shows the sensitivity of method 1; the slides give kappa = 0.41 (L2 s13).
kappa_eq_all = kappa * np.sqrt(tau_b / tau_1)
kappa_eq_nolow = kappa * np.sqrt(tau_b_nolow / tau_1)
print(f"kappa that would make method 1 equal method 2: {kappa_eq_all:.3f} (all points), "
      f"{kappa_eq_nolow:.3f} (without lowest) instead of {kappa}")

def tex_sci(x, digits=1):
    """Number as LaTeX, e.g. 4.3e5 -> 4.3\\cdot10^{5}"""
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return f"\\ensuremath{{{mantissa}\\cdot10^{{{int(exponent)}}}}}"

# Numbers for the Overleaf text (read there with \input{q1_numbers_method2})
macros = {
    "TauRAll": f"{tau_b:.2f}", "UstarRAll": f"{u_star_2:.4f}", "RsqRAll": f"{r_squared:.3f}",
    "TauRNoLow": f"{tau_b_nolow:.2f}", "UstarRNoLow": f"{u_star_2_nolow:.4f}",
    "RsqRNoLow": f"{r_squared_nolow:.3f}",
    "DTauR": f"{abs(d_tau):.2f}", "DTauRpct": f"{100 * abs(d_tau) / tau_b:.1f}",
    "ZhLow": f"{z_values[low][0]:.3f}", "ZLow": f"{z_low_m:.2f}",
    "TauLowMeas": f"{tau_values[low][0]:.2f}", "TauLowPred": f"{tau_low_pred:.2f}",
    "ResLow": f"{abs(res_low):.2f}",
    "ResLowSigma": f"{abs(res_low) / sigma_other:.1f}" if sigma_ok else "n/a",
    "SigmaOther": f"{sigma_other:.2f}", "ZplusLow": tex_sci(z_plus_low),
    "ViscLow": tex_sci(tau_visc_low), "WMax": tex_sci(w_max),
    "DiffAll": f"{tau_1 - tau_b:.2f}", "DiffAllPctOne": f"{100 * (tau_1 - tau_b) / tau_1:.1f}",
    "DiffAllPctTwo": f"{100 * (tau_1 - tau_b) / tau_b:.1f}",
    "NR": f"{len(z_values)}", "NRNoLow": f"{int((~low).sum())}",
    "DiffNoLow": f"{tau_1 - tau_b_nolow:.2f}", "DiffNoLowPctOne": f"{100 * (tau_1 - tau_b_nolow) / tau_1:.1f}",
    "DiffNoLowPctTwo": f"{100 * (tau_1 - tau_b_nolow) / tau_b_nolow:.1f}",
    "KappaEqLow": f"{min(kappa_eq_all, kappa_eq_nolow):.2f}",
    "KappaEqHigh": f"{max(kappa_eq_all, kappa_eq_nolow):.2f}",
}
with open(folder / "q1_numbers_method2.tex", "w") as f:
    for name, value in macros.items():
        f.write(f"\\newcommand{{\\Qone{name}}}{{{value}}}\n")

# ==========================================
# STEP 10: CHECKS OF THE STATEMENTS IN THE REPORT TEXT
# ==========================================

# Every line is a statement in the Overleaf text that depends on these data.
# All lines should say OK. If one says FALSE, change that statement in the text.
mid = (z_values > 0.15) & (z_values < 0.5)          # mid-depth
upper = z_values > 0.5                               # upper part
checks = {
    "tau_R > 0 at all heights": bool(np.all(tau_values > 0)),
    "mean w/U is small at all heights (|w/U| < 1e-3)": bool(w_max < 1e-3),
    "the lowest measurement lies below the line through the other points": bool(res_low < 0),
    "the lowest point is outside the viscous sublayer (z+ > 5)": bool(z_plus_low > 5),
    "the viscous stress at the lowest point is below 1% of the total stress": bool(tau_visc_low < 0.01 * tau_tot_low),
    "the same two statements hold for nu at 10 C (water temperature not given)":
        bool(z_low_m * u_star_1 / nu_cold > 5 and tau_visc_low * nu_cold / nu < 0.01 * tau_tot_low),
    "excluding the lowest point raises tau_b,2": bool(d_tau > 0),
    "method 1 gives a higher tau_b than method 2 (both versions)": bool(tau_1 > max(tau_b, tau_b_nolow)),
    "measured tau_R lies below the total-stress line of method 1 at every height": bool(np.all(tau_values < tau_1 * (1 - z_values))),
    "tau_b,1 with all points is still above both tau_b,2 values": bool(m1["tau_all"] > max(tau_b, tau_b_nolow)),
    "the highest tau_b,2 is below the lowest tau_b,1 of the sensitivity table": bool(max(tau_b, tau_b_nolow) < m1["tau_lowest"]),
    "tau_R lies above both fitted lines at mid-depth (0.15 < z/h < 0.5, on average)": bool(res_1[mid].mean() > 0 and res_2[mid].mean() > 0),
    "tau_R lies below both fitted lines in the upper part (z/h > 0.5, on average)": bool(res_1[upper].mean() < 0 and res_2[upper].mean() < 0),
}
print("\nCHECKS OF THE STATEMENTS IN THE REPORT TEXT (method 2 and comparison)")
for text, ok in checks.items():
    print(f"  {'OK   ' if ok else 'FALSE'}  {text}")
if all(checks.values()):
    print("  -> all statements are supported by the data.")
else:
    print("  -> at least one statement is NOT supported: change that statement in the text.")