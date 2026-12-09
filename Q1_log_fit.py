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
kappa = 0.41   # Von Karman constant [SLIDE L2 s13, WS1 s7]
nu = 1.05e-6   # Kinematic viscosity seawater at 20 C [m2/s] [SLIDE L1 s7]
nu_cold = 1.35e-6   # Same at 10 C [m2/s] [SLIDE L1 s7]; the water temperature is not given, so STEP 8 checks that nothing changes
g = 9.81       # Gravitational acceleration [m/s2] (only used for the Chezy remark in STEP 5)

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

    # Dimensionless horizontal velocity u/U (README: 0 = time, 1 = u/U, 2 = w/U)
    u = np.loadtxt(file, usecols=1)

    # Time-averaged velocity [SLIDE WS1 s9: overbar = time average]
    u_mean = np.mean(u)

    z_values.append(z_h)
    u_mean_values.append(u_mean)

z_values = np.array(z_values)
u_mean_values = np.array(u_mean_values)

# Sort measurements by height (glob sorts the file names alphabetically)
order = np.argsort(z_values)
z_values = z_values[order]
u_mean_values = u_mean_values[order]

# Check: the file names must give 0 < z/h < 1
if not np.all((z_values > 0) & (z_values < 1)):
    raise ValueError("z/h must lie between 0 and 1: check the file names (Z_<z/h in %>.dat).")

# ==========================================
# STEP 3: CHOOSE FIT RANGE (semi-log plot + local slopes)
# ==========================================

# [SLIDE L2 s13] Log law: u = (u*/kappa) ln(z/z0)
# [DERIVED] -> straight line when z is on a log axis, slope du/d(ln z) = u*/kappa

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

# --- Fit range ---
# [SLIDE L2 s13] The law of the wall is derived for z+ >~ 30 and z << h.
# [SLIDE L2 s15] In open-channel flow the log law is a good fit over most of the depth.
# The slides give no number for the limits, so z/h < 0.62 is NOT a theoretical boundary.
# [DATA] It is a choice based on the semi-log plot and the local slopes (fit_range.png):
#   - lower limit: none. The local slopes of the lowest points scatter around u*/kappa like the rest.
#   - upper limit: the local slopes scatter around u*/kappa up to z = 15.4 m and are
#     clearly lower above it (profile flattens, end of the log region).
# STEP 5b shows how much the result depends on this choice.
z_max = 0.62
mask = z_values < z_max

z_fit = z_values[mask]
u_fit = u_mean_values[mask]

print("\nPoints used for logarithmic fit:")
print(z_fit)
print(f"Number of points: {len(z_fit)}")

# --- Figure to check the fit range ---
z_m = z_values * h                       # [m]
u_ms = u_mean_values * U                 # [m/s]
z_mid = np.sqrt(z_m[:-1] * z_m[1:])      # height of each local slope (geometric mean)
A, B = np.polyfit(np.log(z_m[mask]), u_ms[mask], 1)   # only for this plot; A = u*/kappa
zl = np.geomspace(z_m.min(), z_m.max(), 100)
up = z_mid < z_max * h                   # local slopes that lie inside the fit range

# --- The local slopes in numbers (used in the Overleaf text and in the checks of STEP 8) ---
# [DATA] z is sorted, so the slopes inside the fit range come first.
n_in = int(up.sum())                                  # number of local slopes inside the fit range
i_dip = int(np.argmax(np.abs(slopes[:n_in] - A)))     # slope inside the range that deviates most from u*/kappa
has_pair = i_dip + 1 < n_in                           # is the next slope also inside the range?
slope_dip = slopes[i_dip]
slope_next = slopes[i_dip + 1] if has_pair else np.nan
rest_in = np.delete(slopes[:n_in], [i_dip, i_dip + 1] if has_pair else [i_dip])   # the other slopes inside the range
slopes_above = slopes[~up]                            # slopes above the fit range
print(f"\nInside the fit range: {len(rest_in)} slopes lie between {rest_in.min():.3f} and {rest_in.max():.3f} m/s "
      f"(u*/kappa = {A:.3f} m/s);")
print(f"the pair z = {z_m[i_dip]:.1f} - {z_m[i_dip + 1]:.1f} m and {z_m[i_dip + 1]:.1f} - "
      f"{z_m[min(i_dip + 2, len(z_m) - 1)]:.1f} m has {slope_dip:.3f} and {slope_next:.3f} m/s;")
print(f"above the fit range: {len(slopes_above)} slopes between {slopes_above.min():.3f} and {slopes_above.max():.3f} m/s.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
ax1.plot(A * np.log(zl) + B, zl, "k--", lw=1)
ax1.scatter(u_ms[mask], z_m[mask], color="blue")
ax1.scatter(u_ms[~mask], z_m[~mask], color="gray")
ax2.scatter(slopes[up], z_mid[up], color="blue")
ax2.scatter(slopes[~up], z_mid[~up], color="gray")
ax2.axvline(A, color="k", ls="--", lw=1)
for ax in (ax1, ax2):
    ax.axhline(z_max * h, color="gray", ls=":")
ax1.set_yscale("log")
ax1.set_xlabel("mean velocity [m/s]")
ax1.set_ylabel("height z [m] (log scale)")
ax2.set_xlabel("local slope du/d(ln z) [m/s]")
plt.tight_layout()
plt.savefig(folder / "fit_range.png", dpi=200)
plt.close()

# ==========================================
# STEP 4: LOGARITHMIC REGRESSION
# ==========================================

# [DERIVED] from the log law: u/U = a * ln(z/h) + b
# with a = u*/(kappa U) and b = a * ln(h/z0)

a, b = np.polyfit(np.log(z_fit), u_fit, 1)

# Fitted curve within selected region
z_line = np.linspace(min(z_fit), z_max, 300)
u_line = a * np.log(z_line) + b

# ==========================================
# STEP 5: PHYSICAL PARAMETERS
# ==========================================

# Friction velocity [m/s] [DERIVED from a = u*/(kappa U)]
u_star = a * kappa * U

# Roughness length z0 [m] [DERIVED from b = a ln(h/z0)] (height where the fitted log profile reaches u = 0)
z0 = h * np.exp(-b / a)

# Roughness height ks [m] [SLIDE L2 s13: z0 = ks/30]
k_s = 30 * z0

# Bed shear stress [Pa] [SLIDE L2 s13: u* = sqrt(tau_b/rho)]
tau_b = rho * u_star**2

# R-squared (statistics, not from the slides): 1 - SS_residual / SS_total,
# with SS_total taken around the mean of the measured values u/U
u_predicted = a * np.log(z_fit) + b

ss_res = np.sum((u_fit - u_predicted)**2)
ss_tot = np.sum((u_fit - np.mean(u_fit))**2)

r_squared = 1 - ss_res / ss_tot

# --- Check 1 [SLIDE L2 s13]: wall units and rough bed ---
z_plus = z_values * h * u_star / nu          # all points
ks_plus = u_star * k_s / nu

print("\nz+ per point:", np.round(z_plus))
print(f"viscous sublayer (z+ = 5):  z = {5*nu/u_star*1e3:.3f} mm")
print(f"log layer starts (z+ = 30): z = {30*nu/u_star*1e3:.3f} mm")
print("all points have z+ > 30:", bool(np.all(z_plus > 30)))
# z+ > 30 is only a NECESSARY condition for the log layer: the layer also needs z << h
# (L2 s13). So z+ alone does not prove that a point lies in the log layer; that is judged
# from the local slopes in STEP 3.
print(f"ks+ = {ks_plus:.2e}  (rough if > 70)")
# ks+ > 70 means a hydraulically rough bed [SLIDE L2 s13]. ks comes from the fit itself,
# so this is a consistency check with the assumed rough law, not an independent proof.

# --- Check 2 [SLIDE L2 s15]: depth average of the fitted profile should be close to U ---
# Assumptions: steady uniform flow, and the log law holds over the whole depth, so that
# U = (u*/kappa) [ln(h/z0) - 1] (depth average of the log profile, z0 << h).
# The fit only uses z/h < 0.62, so this extrapolates the fitted log law to the surface.
U_calc = (u_star / kappa) * (np.log(h / z0) - 1)
print(f"depth average of fit = {U_calc:.3f} m/s  (given U = {U} m/s)")

# --- Check 3 [SLIDE L2 s15]: the point velocity at z = h/e equals the depth average ---
i_e = np.argmin(np.abs(z_values - 1 / np.e))
u_at_e = u_mean_values[i_e] * U
print(f"measured velocity at z/h = {z_values[i_e]:.3f} (closest to 1/e = {1/np.e:.3f}): "
      f"{u_at_e:.3f} m/s")

# --- Check 4 [SLIDE L2 s3, s15, s21]: Reynolds number of the flow (L = h) ---
Re = U * h / nu
print(f"Re = U h / nu = {Re:.2e}  (laminar only for Re < about 500, L2 s15)")

# --- Check 5 [SLIDE L2 appendix 3/3]: Chezy coefficient of the fitted roughness ---
# C = (sqrt(g)/kappa) ln(h / (e z0)); typical values 60 - 100 m^0.5/s for sandy coastal seas
chezy = np.sqrt(g) / kappa * np.log(h / (np.e * z0))
print(f"ks/h = {k_s / h:.3f},  Chezy C = {chezy:.0f} m^0.5/s")

# ==========================================
# STEP 5b: SENSITIVITY TO THE FIT RANGE
# ==========================================

# [DATA] z/h < 0.62 is a data-dependent choice (STEP 3). The same fit (STEP 4 and 5)
# is repeated for other limits to see how much the result depends on it.
# The limits are illustrative, not theoretical. Last row: the three lowest points left out.

def log_fit(mask_fit):
    """Same formulas as STEP 4 and 5, for the selected points."""
    z_sel = z_values[mask_fit]
    u_sel = u_mean_values[mask_fit]
    a_s, b_s = np.polyfit(np.log(z_sel), u_sel, 1)
    u_star_s = a_s * kappa * U
    z0_s = h * np.exp(-b_s / a_s)
    res = u_sel - (a_s * np.log(z_sel) + b_s)
    r2_s = 1 - np.sum(res**2) / np.sum((u_sel - np.mean(u_sel))**2)
    return len(z_sel), u_star_s, rho * u_star_s**2, 30 * z0_s, r2_s

upper_limits = (0.3, 0.4, 0.5, 0.62, 0.7, 0.8, 0.9, 1.0)
rows = [(f"z/h < {lim:.2f}", f"$z/h < {lim:.2f}$", z_values < lim) for lim in upper_limits]
no_low = mask.copy()
no_low[:3] = False                          # the three lowest points left out (points are sorted by height)
rows.append((f"z/h < {z_max:.2f}, 3 lowest left out", f"$z/h < {z_max:.2f}$, 3 lowest left out", no_low))

print("\nSENSITIVITY OF METHOD 1 TO THE FIT RANGE")
print("range                              n   u* [m/s]   tau_b [Pa]   ks [m]      R2")

table_rows = []
tau_by_limit = {}                           # tau_b for the plain upper limits
tau_rows, r2_rows = [], []                  # all rows of the table
previous_mask = None
for (label, label_tex, m), lim in zip(rows, list(upper_limits) + [None]):
    n_s, u_star_s, tau_s, ks_s, r2_s = log_fit(m)
    if lim is not None:
        tau_by_limit[lim] = tau_s
    tau_rows.append(tau_s)
    r2_rows.append(r2_s)
    same = "   (same points as the row above)" if (previous_mask is not None and np.array_equal(m, previous_mask)) else ""
    previous_mask = m
    print(f"{label:<32} {n_s:3d}   {u_star_s:.4f}     {tau_s:7.2f}     {ks_s:5.2f}   {r2_s:.4f}{same}")
    table_rows.append(f"{label_tex} & {n_s} & {u_star_s:.4f} & {tau_s:.2f} & {ks_s:.2f} & {r2_s:.4f} \\\\")

# Complete tabular for the Overleaf text (read there with \input{sensitivity_table})
header = ("\\begin{tabular}{lccccc}\n\\hline\n"
          "Range & $n$ & $u_*$ (m/s) & $\\tau_{b,1}$ (Pa) & $k_s$ (m) & $R^2$ \\\\\n\\hline\n")
(folder / "sensitivity_table.tex").write_text(
    header + "\n".join(table_rows) + "\n\\hline\n\\end{tabular}\n")

# Spread of tau_b for upper limits 0.3 - 0.7 (where the profile is still logarithmic)
core_limits = (0.3, 0.4, 0.5, 0.62, 0.7)
tau_core = [tau_by_limit[lim] for lim in core_limits]
tau_min, tau_max = min(tau_core), max(tau_core)
tau_all = tau_by_limit[1.0]
tau_no_low = tau_rows[-1]
tau_lowest, tau_highest = min(tau_rows), max(tau_rows)
r2_min = min(r2_rows)
print(f"\ntau_b for upper limits 0.3 - 0.7: {tau_min:.2f} - {tau_max:.2f} Pa")
print(f"tau_b with all {len(z_values)} points: {tau_all:.2f} Pa")
print(f"tau_b without the three lowest points: {tau_no_low:.2f} Pa "
      f"({100 * (tau_no_low - tau_b) / tau_b:+.1f}% compared with the baseline)")
print(f"lowest / highest tau_b in the table: {tau_lowest:.2f} / {tau_highest:.2f} Pa;  lowest R2 in the table: {r2_min:.4f}")

# ==========================================
# STEP 6: PRINT RESULTS
# ==========================================

print("\nMETHOD 1 - LOGARITHMIC VELOCITY PROFILE")
print("---------------------------------------")
print(f"Fit range: z/h < {z_max}  ({len(z_fit)} points)")
print(f"Coefficient a = {a:.6f}   (u/U = a ln(z/h) + b, dimensionless)")
print(f"Coefficient b = {b:.6f}")
print(f"R-squared = {r_squared:.4f}")
print(f"Friction velocity u* = {u_star:.6f} m/s")
print(f"Roughness length z0 = {z0:.6f} m")
print(f"Roughness height ks = {k_s:.3f} m")
print(f"Bed shear stress = {tau_b:.4f} Pa")

# Save results for the comparison in Q1_Reynolds_stress.py
with open(folder / "method1_result.json", "w") as f:
    json.dump({"tau_b": float(tau_b), "u_star": float(u_star),
               "z0": float(z0), "k_s": float(k_s),
               "z_max": z_max, "n": int(len(z_fit)),
               "tau_min": float(tau_min), "tau_max": float(tau_max),
               "tau_all": float(tau_all), "tau_no_low": float(tau_no_low),
               "tau_lowest": float(tau_lowest)}, f, indent=2)

# Numbers for the Overleaf text (read there with \input{q1_numbers_method1}), so that
# no number has to be typed by hand
def tex_sci(x, digits=1):
    """Number as LaTeX, e.g. 4.3e5 -> 4.3\\cdot10^{5}"""
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return f"\\ensuremath{{{mantissa}\\cdot10^{{{int(exponent)}}}}}"

# [DATA] The point shared by the two deviating slopes: how far is it from the fitted line?
res_shared = (u_mean_values[i_dip + 1] - (a * np.log(z_values[i_dip + 1]) + b)) * U   # [m/s]
print(f"\nThe point at z = {z_m[i_dip + 1]:.1f} m (shared by the two deviating slopes) lies "
      f"{abs(res_shared):.3f} m/s {'below' if res_shared < 0 else 'above'} the fitted line.")

macros = {
    "NLog": f"{len(z_fit)}", "NAll": f"{len(z_values)}",
    "ZhMin": f"{z_values.min():.3f}", "ZhMax": f"{z_values.max():.3f}",
    "ZLower": f"{z_fit.min() * h:.2f}", "ZUpper": f"{z_fit.max() * h:.1f}",
    "Re": tex_sci(Re),
    "ALog": f"{a:.4f}", "BLog": f"{b:.4f}", "RsqLog": f"{r_squared:.3f}",
    "UstarLog": f"{u_star:.4f}", "ZzeroLog": f"{z0:.4f}", "KsLog": f"{k_s:.2f}",
    "KsOverH": f"{k_s / h:.2f}", "Chezy": f"{chezy:.0f}",
    "TauLog": f"{tau_b:.2f}", "KsplusLog": tex_sci(ks_plus),
    "ZplusMinLog": tex_sci(z_plus.min()), "ZplusMaxLog": tex_sci(z_plus.max()),
    "SublayerLog": f"{5 * nu / u_star * 1e3:.3f}", "LogstartLog": f"{30 * nu / u_star * 1e3:.3f}",
    "UavgLog": f"{U_calc:.2f}", "UavgDevLog": f"{100 * abs(U_calc - U) / U:.1f}",
    "ZhAtE": f"{z_values[i_e]:.2f}", "UAtE": f"{u_at_e:.2f}",
    "UAtEDev": f"{100 * abs(u_at_e - U) / U:.1f}",
    "SlopeFit": f"{A:.2f}", "SlopeOne": f"{slopes[0]:.3f}", "SlopeTwo": f"{slopes[1]:.3f}",
    "SlopeLoFit": f"{rest_in.min():.3f}", "SlopeHiFit": f"{rest_in.max():.3f}",
    "DipA": f"{slope_dip:.3f}", "DipB": f"{slope_next:.3f}", "DipMean": f"{np.mean([slope_dip, slope_next]):.3f}",
    "DipZLo": f"{z_m[i_dip]:.1f}", "DipZMid": f"{z_m[i_dip + 1]:.1f}",
    "DipZHi": f"{z_m[min(i_dip + 2, len(z_m) - 1)]:.1f}", "DipRes": f"{abs(res_shared):.3f}",
    "SlopeLoAbove": f"{slopes_above.min():.3f}", "SlopeHiAbove": f"{slopes_above.max():.3f}",
    "NAbove": f"{len(slopes_above)}",
    "ZmaxFit": f"{z_max:.2f}", "ZThird": f"{z_values[2] * h:.2f}",
    "CoreLo": f"{min(core_limits):.1f}", "CoreHi": f"{max(core_limits):.1f}",
    "TauLogAll": f"{tau_all:.2f}", "TauLogNoLow": f"{tau_no_low:.2f}",
    "TauLogNoLowPct": f"{100 * abs(tau_no_low - tau_b) / tau_b:.1f}",
    "TauLogMin": f"{tau_min:.2f}", "TauLogMax": f"{tau_max:.2f}",
    "TauLogLowest": f"{tau_lowest:.2f}", "RsqSensMin": f"{r2_min:.3f}",
}
with open(folder / "q1_numbers_method1.tex", "w") as f:
    for name, value in macros.items():
        f.write(f"\\newcommand{{\\Qone{name}}}{{{value}}}\n")

# ==========================================
# STEP 7: PLOT
# ==========================================

fig, ax = plt.subplots(figsize=(8, 7))

# Measurements not used in fit (above the log region)
ax.scatter(
    u_mean_values[~mask] * U,
    z_values[~mask] * h,
    color="gray",
    label=f"Measurements not used (z/h ≥ {z_max})"
)

# Measurements used in fit
ax.scatter(
    u_fit * U,
    z_fit * h,
    color="blue",
    label=f"Measurements used for fit (n = {len(z_fit)})",
    zorder=3
)

# Logarithmic fit (only over the fitted range)
ax.plot(
    u_line * U,
    z_line * h,
    color="red",
    linewidth=2,
    label=f"Logarithmic fit: u* = {u_star:.3f} m/s, "
          f"τb = {tau_b:.1f} Pa"
)

ax.set_xlabel("Mean horizontal velocity [m/s]")
ax.set_ylabel("Height above seabed [m]")
ax.set_title("Method 1 - Logarithmic Velocity Profile")

ax.legend(loc="upper left")
ax.grid(True)
ax.set_ylim(0, h)

# Check: no measurement lies outside the plot limits
x_lo, x_hi = ax.get_xlim()
y_lo, y_hi = ax.get_ylim()
assert np.all((u_mean_values * U >= x_lo) & (u_mean_values * U <= x_hi)), "a point lies outside the x-limits"
assert np.all((z_values * h >= y_lo) & (z_values * h <= y_hi)), "a point lies outside the y-limits"

fig.savefig(folder / "method1_log_fit.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ==========================================
# STEP 8: CHECKS OF THE STATEMENTS IN THE REPORT TEXT
# ==========================================

# Every line is a statement in the Overleaf text that depends on these data.
# All lines should say OK. If one says FALSE, change that statement in the text.
tau_seq = [tau_by_limit[lim] for lim in (0.7, 0.8, 0.9, 1.0)]
checks = {
    "all points have z+ > 30": bool(np.all(z_plus > 30)),
    "ks+ > 70 (hydraulically rough)": bool(ks_plus > 70),
    "Re > 500 (turbulent)": bool(Re > 500),
    "depth average of the fit within 5% of U": abs(U_calc - U) / U < 0.05,
    "measured velocity near z = h/e within 5% of U": abs(u_at_e - U) / U < 0.05,
    "two lowest local slopes within 25% of u*/kappa": bool(np.all(np.abs(slopes[:2] - A) < 0.25 * A)),
    "all local slopes inside the fit range, except the pair, within 25% of u*/kappa": bool(np.all(np.abs(rest_in - A) < 0.25 * A)),
    "the pair: the two slopes deviate in opposite directions and average to within 25% of u*/kappa":
        bool(has_pair and (slope_dip - A) * (slope_next - A) < 0 and abs(np.mean([slope_dip, slope_next]) - A) < 0.25 * A),
    "the point shared by the pair lies below the fitted line": bool(has_pair and res_shared < 0),
    "local slopes above the fit range all below half of u*/kappa": bool(np.all(slopes[~up] < 0.5 * A)),
    "tau_b,1 spread for upper limits 0.3 - 0.7 below 5% of its mean": (tau_max - tau_min) / np.mean(tau_core) < 0.05,
    "tau_b,1 decreases for upper limits 0.7 -> 1.0 and ends below the 0.3 - 0.7 values": bool(np.all(np.diff(tau_seq) < 0) and tau_all < tau_min),
    "tau_b,1 without the 3 lowest points within 5% of the baseline": abs(tau_no_low - tau_b) / tau_b < 0.05,
    "the rows z/h < 0.62 and z/h < 0.70 of the sensitivity table select the same points": bool(np.array_equal(mask, z_values < 0.7)),
    "z+ > 30, ks+ > 70 and Re > 500 also hold for nu at 10 C (water temperature not given)":
        bool(np.all(z_values * h * u_star / nu_cold > 30) and u_star * k_s / nu_cold > 70 and U * h / nu_cold > 500),
}
print("\nCHECKS OF THE STATEMENTS IN THE REPORT TEXT (method 1)")
for text, ok in checks.items():
    print(f"  {'OK   ' if ok else 'FALSE'}  {text}")
if all(checks.values()):
    print("  -> all statements are supported by the data.")
else:
    print("  -> at least one statement is NOT supported: change that statement in the text.")