
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass, replace
from scipy.special import jv, yv, kve, hankel2, kv
from scipy.integrate import simpson
from scipy.optimize import brentq, minimize_scalar

OUT = Path(".")                                      # the two figures are written here
trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
g = 9.81            # gravitational acceleration [m/s^2]


@dataclass(frozen=True)
class Params:
    """Input of the problem. The default values are those of our column of Tables 2 and 3 of the assignment."""
    h: float = 25.0           # water depth [m] (Table 2)
    D: float = 5.5            # diameter [m] (Table 2); the tower has the same D and t (Figure 1 shows one rho A and one EI)
    t_wall: float = 0.100     # wall thickness [m] (Table 3)
    H: float = 105.0          # height of the top above the still-water level [m] (Table 3)
    M_rna: float = 450e3      # mass of the RNA [kg] (Table 3)
    c_aero: float = 35e3      # aerodynamic damping at the top [N s/m] (Table 3): Question 2 only, so not used in Question 1
    rho: float = 1025.0       # density of sea water [kg/m^3] (assignment Table 4; L1 slide 7)
    # OWN ASSUMPTIONS (not given in the assignment; it asks for characteristic values of the unknown parameters):
    E: float = 210e9          # Young's modulus of steel [Pa]
    rho_s: float = 7850.0     # density of steel [kg/m^3]; the pile and tower are hollow and filled with air
    J_rna: float = 0.0        # rotational inertia of the RNA [kg m^2]: shown in Figure 1 (M, J) but not given in Table 3, so neglected

    @property
    def R(self):  return self.D / 2
    @property
    def L(self):  return self.h + self.H
    @property
    def A(self):  return np.pi * self.t_wall * (self.D - self.t_wall)                       # = pi/4 (D^2 - (D - 2 t)^2)
    @property
    def I(self):  return np.pi / 64 * (self.D**4 - (self.D - 2 * self.t_wall)**4)
    @property
    def EI(self): return self.E * self.I
    @property
    def m(self):  return self.rho_s * self.A                                                 # mass of the pile per unit length [kg/m]


P0 = Params()
print(f"A = {P0.A:.4f} m2, I = {P0.I:.4f} m4, EI = {P0.EI:.4e} N m2, m = {P0.m:.1f} kg/m, L = {P0.L:.0f} m, R = {P0.R:.3f} m")
print(f"displaced water per metre rho pi R^2 = {P0.rho * np.pi * P0.R**2:.0f} kg/m (steel of the pile: {P0.m:.0f} kg/m)")


# %% 2. Wave field of Part I, Question 4a (random-phase model; L5 slide 5 and appendix 2/4; Doppler shift L4 slide 18)

def pierson_moskowitz(f, Hs, Tp):
    """Pierson-Moskowitz spectrum, written with Hs and Tp (L5 slide 12)."""
    fp = 1 / Tp
    return 5 / 16 * Hs**2 * fp**4 * f**-5 * np.exp(-5 / 4 * (fp / f)**4)

def jonswap(f, Hs, Tp, gamma=3.3, sigma_low=0.07, sigma_high=0.09):
    """JONSWAP spectrum (L5 slide 12): Pierson-Moskowitz times a peak enhancement; A_gamma keeps m0 = Hs^2 / 16."""
    fp = 1 / Tp
    sigma = np.where(f <= fp, sigma_low, sigma_high)
    peak = gamma ** np.exp(-(f - fp)**2 / (2 * sigma**2 * fp**2))
    return (1 - 0.287 * np.log(gamma)) * pierson_moskowitz(f, Hs, Tp) * peak

def real_wavenumber(omega, depth):
    """Positive real root k of omega^2 = g k tanh(k depth) (L3 slide 14), Newton-Raphson from the deep-water value (L3 appendix 2/5)."""
    omega = np.asarray(omega, dtype=float)
    k = omega**2 / g
    for _ in range(200):
        th = np.tanh(k * depth)
        dk = (g * k * th - omega**2) / (g * th + g * k * depth / np.cosh(k * depth)**2)
        k = k - dk
        if np.max(np.abs(dk / k)) < 1e-14:
            break
    return k

def wave_field_Q4a(Hm0=7.0, Tp=10.0, gamma=3.3, depth=25.0, U_cur=1.5, D_rec=3600.0, dt=0.25, seed=42):
    """The linear random-phase record of Question 4a. Components i = 1 ... N with amplitude a_i, intrinsic frequency sigma_i, wave number k_i,
    absolute frequency omega_i = sigma_i + k_i U seen by the fixed structure, and random phase alpha_i, so that eta(t) = sum_i a_i cos(alpha_i - omega_i t)
    at x = 0. Hm0 = 7 m and gamma = 3.3 as in Question 3; Tp = 10 s is our own assumption of Part I; U = 1.5 m/s (Table 2) is taken as a following current."""
    fp = 1 / Tp
    df = 1 / D_rec                                          # L5 slide 7
    f_syn = np.arange(df, 5 * fp + df / 2, df)              # up to 5 fp, as in Question 3
    a = np.sqrt(2 * jonswap(f_syn, Hm0, Tp, gamma) * df)    # a_i = sqrt(2 E(f_i) df)
    sigma = 2 * np.pi * f_syn                               # intrinsic frequency
    k = real_wavenumber(sigma, depth)                       # sigma^2 = g k tanh(k h)
    omega = sigma + k * U_cur                               # absolute frequency of a fixed observer (L4 slide 18)
    alpha = np.random.default_rng(seed).uniform(0, 2 * np.pi, size=f_syn.size)
    t = np.arange(0, D_rec, dt)
    return dict(f=f_syn, a=a, sigma=sigma, k=k, omega=omega, alpha=alpha, t=t, df=df, dt=dt, U=U_cur)

def synthesise(weights, omega, t, block=1500):
    """Real part of sum_i weights_i exp(i omega_i t) for every t (blocks of time keep the memory small)."""
    out = np.empty(t.size)
    for i0 in range(0, t.size, block):
        out[i0:i0 + block] = (np.exp(1j * np.outer(t[i0:i0 + block], omega)) @ weights).real
    return out

def synthesise_many(weights, omega, t, block=1000):
    """The same for several sets of weights at once: weights has shape (components, sections); the result has shape (t, sections)."""
    out = np.empty((t.size, weights.shape[1]))
    for i0 in range(0, t.size, block):
        out[i0:i0 + block] = (np.exp(1j * np.outer(t[i0:i0 + block], omega)) @ weights).real
    return out

def zero_upcrossings(x):
    return np.where((x[:-1] < 0) & (x[1:] >= 0))[0] + 1

W4a = wave_field_Q4a()
t, a, alpha, omega_rec, sigma_rec, k_rec = (W4a[key] for key in ("t", "a", "alpha", "omega", "sigma", "k"))
eta_hat = a * np.exp(-1j * alpha)                           # complex elevation amplitude: eta(t) = Re sum_i eta_hat_i exp(i omega_i t)
eta = synthesise(eta_hat, omega_rec, t)

# Check against the values printed in the report for Question 4a (Table 6 and text): the record must be the same one.
up = zero_upcrossings(eta)
crest_trough = np.array([eta[i0:i1].max() - eta[i0:i1].min() for i0, i1 in zip(up[:-1], up[1:])])
ref_4a = [("Hm0 = 4 std(eta) [m]", 4 * np.std(eta), 7.11, 0.005),
          ("skewness [-]", np.mean((eta - eta.mean())**3) / np.std(eta)**3, 0.03, 0.005),
          ("zero-crossing period Tz [s]", (t[up[-1]] - t[up[0]]) / (len(up) - 1), 6.86, 0.005),
          ("largest wave height [m]", crest_trough.max(), 12.03, 0.005),
          ("number of waves [-]", float(crest_trough.size), 524, 0.5)]
for name, value, report, tol in ref_4a:
    print(f"record of Question 4a: {name:30s} {value:8.2f}  (report {report})  {'OK' if abs(value - report) <= tol else 'DIFFERENT'}")
print(f"{a.size} components, absolute frequencies {omega_rec.min() / 2 / np.pi:.4f} ... {omega_rec.max() / 2 / np.pi:.3f} Hz, spacing near 0.23 Hz: "
      f"{np.median(np.diff(omega_rec[(omega_rec > 1.3) & (omega_rec < 1.6)])) * 1e3:.2f} mrad/s")


# %% 3. Fluid: wave force and fluid reaction of a vertical cylinder (L15 slides 8-16, L16 slides 6-12)

def imaginary_wavenumbers(omega, depth, n_modes):
    """kappa_n for n = 2 ... n_modes: the imaginary roots k_n = -i kappa_n of omega^2 = g k tanh(k depth) (L15 slide 13), i.e.
    omega^2 = -g kappa tan(kappa depth), with kappa_n depth in ((n - 3/2) pi, (n - 1) pi). One root per interval, found by bisection."""
    mu = omega**2 * depth / g
    j = np.arange(1, n_modes)                                   # n = j + 1
    lo = (j - 0.5) * np.pi + 1e-9
    hi = j * np.pi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        below = mid * np.tan(mid) + mu < 0                      # x tan x + mu increases from -inf to mu on the interval
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi) / depth

def hydrodynamics(omega, n_modes, p=P0):
    """Everything of the fluid that the pile equation needs at one frequency (L15, L16).
    kn  : k_n of the radiated waves, n = 1 ... n_modes (k_1 real, the others imaginary, L16 slide 8)
    N   : Z_n of L15 slide 14, the integral of cosh^2(k_n (z + h)) over the depth
    S   : S_n = -omega^2 rho pi R H1(k_n R) / (k_n H1'(k_n R)), so that the reaction of the fluid is f_rad = sum_n (S_n / N_n) q_n cosh(k_n s)
          with q_n = integral of W cosh(k_n s) ds (OWN DERIVATION from L15 slides 14-15 with v_cx = i omega W)
    Fw  : amplitude of the wave force per unit length at s = h for an elevation amplitude 1 (L16 slide 12, A_1^s and J_1 eliminated)
    dH1, k1 : H1'(k R) and the wave number of the incident wave."""
    h, R, rho = p.h, p.R, p.rho
    k1 = float(real_wavenumber(omega, h))
    x1 = k1 * R
    H1 = jv(1, x1) - 1j * yv(1, x1)                                    # Hankel function of the second kind, H_1^(2)
    dH1 = (jv(0, x1) - 1j * yv(0, x1)) - H1 / x1                       # H1'(x) = H0(x) - H1(x) / x
    kap = imaginary_wavenumbers(omega, h, n_modes)
    xx = kap * R
    K0, K1 = kve(0, xx), kve(1, xx)                                    # scaled modified Bessel functions; H1^(2)(-i x) = -(2/pi) K1(x)
    ratio = np.empty(n_modes, dtype=complex)                           # H1(k_n R) / (k_n H1'(k_n R))
    ratio[0] = H1 / (k1 * dH1)
    ratio[1:] = -K1 / (kap * (K0 + K1 / xx))
    kn = np.concatenate(([k1 + 0j], -1j * kap))
    N = np.empty(n_modes, dtype=complex)
    N[0] = h / 2 * (1 + np.sinh(2 * k1 * h) / (2 * k1 * h))
    N[1:] = h / 2 * (1 + np.sin(2 * kap * h) / (2 * kap * h))
    S = -omega**2 * rho * np.pi * R * ratio
    # incident wave per unit elevation amplitude: Phi_inc = i g / (omega cosh k h) (surface condition of L16 slide 7 with L16 slide 3);
    # A_1^s follows from d(phi_inc + phi_s)/dr = 0 at the fixed cylinder (OWN DERIVATION from L16 slides 6, 8, 9); with the Wronskian
    # J1 H1' - J1' H1 = -2i / (pi x) the force of L16 slide 12 reduces to 4 rho g / (k cosh(k h) H1'(k R)) times cosh k (z + h)
    Fw = 4 * rho * g / (k1 * np.cosh(k1 * h) * dH1)
    return dict(k1=k1, kn=kn, N=N, S=S, Fw=Fw, dH1=dH1, H1=H1, ratio=ratio, kap=kap)


# %% 4. Steady-state response of the whole structure to one regular wave (L16 slides 13-14, L17 slides 3-4)
# Pile equation per frequency (L16 slide 13): EI W'''' - m omega^2 W = f_x(z, omega); f_x = f_wave + f_rad below the sea surface, 0 above it.
# General solution (L16 slide 14):  W = sum_i a_i exp(lam_i (s - o_i)) + sum_n p_n cosh(k_n s)    (water),
#                                   W = sum_i b_i exp(lam_i (s - h - o_i))                         (air),
# with lam = beta (1, -1, i, -i), beta^4 = m omega^2 / EI; the offsets o_i only keep the exponentials small. The reaction of the fluid depends
# on the unknown W, but the orthogonality of the cosh(k_n s) (L15 slide 14) gives p_n as a function of the a_i (OWN DERIVATION):
#   (E I k_n^4 - m omega^2 - S_n) p_n = Fw delta_n1 + (S_n / N_n) sum_i a_i I_ni,   I_ni = integral_0^h exp(lam_i (s - o_i)) cosh(k_n s) ds.
# The eight constants a_i, b_i follow from the conditions at the sea bed, the continuity at z = 0 and the conditions at the top.
# Sign of the shear force: with the principle of virtual work the shear force is -EI W''' (the boundary conditions printed on L16 slide 13
# have the opposite sign for the shear terms). That does not matter here: the sea bed is clamped (K -> infinity) and the interface is continuity.

LAM_UNIT = np.array([1, -1, 1j, -1j])

def phi1(z):
    """(exp(z) - 1) / z, with the limit 1 at z = 0."""
    z = np.asarray(z, dtype=complex)
    small = np.abs(z) < 1e-8
    zs = np.where(small, 1.0, z)
    return np.where(small, 1 + z / 2, np.expm1(zs) / zs)

@dataclass
class Solution:
    omega: float
    a: np.ndarray          # constants of the four homogeneous solutions in the water
    b: np.ndarray          # the same in the air
    p: np.ndarray          # coefficients of cosh(k_n s), n = 1 ... n_modes
    kn: np.ndarray
    lam: np.ndarray
    off_w: np.ndarray
    off_a: np.ndarray
    Dn: np.ndarray         # E I k_n^4 - m omega^2
    Fw: complex
    par: Params
    rcond: float = 0.0     # smallest / largest singular value of the 8 x 8 system: it tends to 0 at a natural frequency of the dry structure

def solve_frequency(omega, p=P0, n_modes=60, c_top=0.0, hydro=True):
    """Complex amplitudes of the response to a regular wave of elevation amplitude 1 and frequency omega.
    c_top is a dashpot at the top (aerodynamic damping, Question 2); hydro=False gives the dry structure (check)."""
    h, H, EI, m = p.h, p.H, p.EI, p.m
    beta = (m * omega**2 / EI)**0.25
    lam = beta * LAM_UNIT
    off_w = np.array([h, 0.0, 0.0, 0.0])
    off_a = np.array([H, 0.0, 0.0, 0.0])
    if hydro:
        hy = hydrodynamics(omega, n_modes, p)
        kn, S, N, Fw = hy['kn'], hy['S'], hy['N'], hy['Fw']
        Dn = EI * kn**4 - m * omega**2
        z1 = lam[None, :] + kn[:, None]
        z2 = lam[None, :] - kn[:, None]
        Ini = 0.5 * h * (phi1(z1 * h) + phi1(z2 * h)) * np.exp(-lam * off_w)[None, :]   # integral_0^h exp(lam (s - o)) cosh(k_n s) ds
        Pmat = ((S / N) / (Dn - S))[:, None] * Ini                                       # p_n = Pmat a + Pw
        Pw = np.zeros(n_modes, dtype=complex)
        Pw[0] = Fw / (Dn[0] - S[0])
    else:
        kn, Dn, Fw = np.zeros(0, dtype=complex), np.zeros(0, dtype=complex), 0.0
        Pmat, Pw = np.zeros((0, 4), dtype=complex), np.zeros(0, dtype=complex)

    def water_basis(s, j):
        """j-th derivative at s of the four homogeneous functions including their fluid coupling, and of the particular solution."""
        cs = np.cosh if j % 2 == 0 else np.sinh
        vec = kn**j * cs(kn * s)                                  # j-th derivative of cosh(k_n s), n = 1 ... n_modes
        return lam**j * np.exp(lam * (s - off_w)) + vec @ Pmat, np.sum(Pw * vec)

    A = np.zeros((8, 8), dtype=complex)
    rhs = np.zeros(8, dtype=complex)
    # sea bed (s = 0): clamped, W = 0 and W' = 0 (Figure 1 of the assignment; the limit of the soil springs of L16 slide 13 for K -> infinity)
    for r, j in enumerate((0, 1)):
        bs, pt = water_basis(0.0, j)
        A[r, :4], rhs[r] = bs, -pt
    # sea surface (s = h): W, W', W'' and W''' continuous (no external load there; the interface of L16 slide 4 and L17 slide 3)
    for j in range(4):
        bs, pt = water_basis(h, j)
        A[2 + j, :4], A[2 + j, 4:], rhs[2 + j] = bs, -lam**j * np.exp(-lam * off_a), -pt
    # top (z = H): -EI W''' = (M omega^2 - i omega c) W (mass and dashpot of the RNA), EI W'' = J omega^2 W' (rotation of the RNA)
    e = np.exp(lam * (H - off_a))
    A[6, 4:] = (-EI * lam**3 - (p.M_rna * omega**2 - 1j * omega * c_top)) * e
    A[7, 4:] = (EI * lam**2 - p.J_rna * omega**2 * lam) * e
    x = np.linalg.solve(A, rhs)
    sv = np.linalg.svd(A, compute_uv=False)
    return Solution(omega, x[:4], x[4:], Pmat @ x[:4] + Pw, kn, lam, off_w, off_a, Dn, Fw, p, sv[-1] / sv[0])

def fields(sol, s):
    """W, W', W'', W''' at heights s above the sea bed (array), for a regular wave of elevation amplitude 1."""
    p = sol.par
    s = np.asarray(s, dtype=float)
    out = np.zeros((4, s.size), dtype=complex)
    w = s <= p.h
    for j in range(4):
        cs = np.cosh if j % 2 == 0 else np.sinh
        sw = s[w][:, None]
        out[j, w] = (sol.a * sol.lam**j * np.exp(sol.lam * (sw - sol.off_w))).sum(1) + (sol.p * sol.kn**j * cs(sol.kn * sw)).sum(1)
        sa = s[~w][:, None] - p.h
        out[j, ~w] = (sol.b * sol.lam**j * np.exp(sol.lam * (sa - sol.off_a))).sum(1)
    return out

def hydrodynamic_force(sol, s):
    """Force per unit length on the pile at heights s <= h: total f, wave part and reaction of the fluid (OWN DERIVATION: f = sum_n D_n p_n cosh k_n s)."""
    s = np.asarray(s, dtype=float)[:, None]
    ch = np.cosh(sol.kn * s)
    f_tot = (sol.Dn * sol.p * ch).sum(1)
    f_wave = sol.Fw * np.cosh(sol.kn[0] * s[:, 0])
    return f_tot, f_wave, f_tot - f_wave

def top_transfer(omega, par=P0, c_top=0.0, n_modes=60):
    """T_w(omega) = W(H) per unit elevation amplitude [m/m]."""
    return fields(solve_frequency(omega, par, n_modes=n_modes, c_top=c_top), np.array([par.L]))[0, 0]

def transfer(omega_arr, par=P0, c_top=0.0, n_modes=60, s_eval=(0.0,)):
    """Transfer functions T_w (top displacement per m of elevation amplitude) and T_M(s) = E I W''(s) [N m per m] of all components."""
    s_eval = np.asarray(s_eval, dtype=float)
    Tw = np.empty(len(omega_arr), dtype=complex)
    TM = np.empty((len(omega_arr), s_eval.size), dtype=complex)
    for i, w_ in enumerate(omega_arr):
        fl = fields(solve_frequency(w_, par, n_modes=n_modes, c_top=c_top), np.concatenate((s_eval, [par.L])))
        TM[i], Tw[i] = par.EI * fl[2, :-1], fl[0, -1]
    return Tw, TM


# %% 5. Independent check of the structural solution: finite-element model (OWN CHECK, not in the slides)
# The same pile equation, solved with cubic Hermite beam elements instead of the closed-form solution of L16 slide 14. The fluid enters through
# the same wave force and the same modal reaction f_rad = sum_n (S_n / N_n) q_n cosh(k_n s), written with the element shape functions:
# (K - omega^2 M - sum_n (S_n / N_n) g_n g_n^T) w = F_wave, with g_n = integral of N^T cosh(k_n s) ds.

def _hermite(l, xi):
    """Cubic Hermite shape functions of an element of length l at the relative positions xi, shape (len(xi), 4)."""
    return np.stack((1 - 3*xi**2 + 2*xi**3, l * (xi - 2*xi**2 + xi**3), 3*xi**2 - 2*xi**3, l * (-xi**2 + xi**3)), axis=1)

def fe_response(omega, p=P0, n_modes=60, c_top=0.0, dz_water=0.25, dz_air=0.5):
    """Nodal displacements and rotations (complex, alternating) of the clamped pile-tower for a wave of elevation amplitude 1, and the nodes."""
    nw, na = int(round(p.h / dz_water)), int(round(p.H / dz_air))
    s_nodes = np.concatenate((np.linspace(0, p.h, nw + 1), np.linspace(p.h, p.L, na + 1)[1:]))
    n_el = s_nodes.size - 1
    ndof = 2 * s_nodes.size
    K = np.zeros((ndof, ndof)); Mm = np.zeros((ndof, ndof))
    hy = hydrodynamics(omega, n_modes, p)
    kn, S, N, Fw = hy['kn'], hy['S'], hy['N'], hy['Fw']
    F = np.zeros(ndof, dtype=complex)
    gmat = np.zeros((ndof, n_modes), dtype=complex)
    xg, wg = np.polynomial.legendre.leggauss(8)
    xi = 0.5 * (xg + 1)
    for e in range(n_el):
        l = s_nodes[e + 1] - s_nodes[e]
        dof = np.arange(2 * e, 2 * e + 4)
        K[np.ix_(dof, dof)] += p.EI / l**3 * np.array([[12, 6*l, -12, 6*l], [6*l, 4*l**2, -6*l, 2*l**2], [-12, -6*l, 12, -6*l], [6*l, 2*l**2, -6*l, 4*l**2]])
        Mm[np.ix_(dof, dof)] += p.m * l / 420 * np.array([[156, 22*l, 54, -13*l], [22*l, 4*l**2, 13*l, -3*l**2], [54, 13*l, 156, -22*l], [-13*l, -3*l**2, -22*l, 4*l**2]])
        if s_nodes[e + 1] <= p.h + 1e-9:                                    # element in the water
            s_g = s_nodes[e] + l * xi
            Nsh = _hermite(l, xi)                                           # (8, 4)
            w_g = 0.5 * l * wg
            F[dof] += Fw * (Nsh * (w_g * np.cosh(kn[0] * s_g))[:, None]).sum(0)
            gmat[dof, :] += np.einsum('qi,qn->in', Nsh, w_g[:, None] * np.cosh(np.outer(s_g, kn)))
    Kfluid = (gmat * (S / N)[None, :]) @ gmat.T
    Mm[-2, -2] += p.M_rna; Mm[-1, -1] += p.J_rna
    Dyn = K - omega**2 * Mm - Kfluid
    Dyn[-2, -2] += 1j * omega * c_top
    free = np.arange(2, ndof)                                               # clamped at s = 0: w = 0 and w' = 0
    u = np.zeros(ndof, dtype=complex)
    u[free] = np.linalg.solve(Dyn[np.ix_(free, free)], F[free])
    return s_nodes, u

def fe_moment(s_nodes, u, p=P0):
    """Bending moment E I W'' at the nodes (from the element on the higher side; from the lower side at the top node)."""
    M = np.zeros(s_nodes.size, dtype=complex)
    for j in range(s_nodes.size):
        e = min(j, s_nodes.size - 2)
        l = s_nodes[e + 1] - s_nodes[e]; xi = (s_nodes[j] - s_nodes[e]) / l
        d = u[2 * e:2 * e + 4]
        M[j] = p.EI * ((-6 + 12*xi) * d[0] / l**2 + (-4 + 6*xi) * d[1] / l + (6 - 12*xi) * d[2] / l**2 + (-2 + 6*xi) * d[3] / l)
    return M


# %% 6. Natural frequency and damping of the structure in the water

def natural_frequency(par=P0, n_modes=60, c_top=0.0, lo=0.9, hi=2.0):
    """First natural frequency in the water = frequency of the maximum of |T_w| (coarse scan, then bounded Brent search) and the peak value."""
    w_scan = np.arange(lo, hi, 1e-3)
    Tabs = np.array([abs(top_transfer(w, par, c_top, n_modes)) for w in w_scan])
    w0 = w_scan[np.argmax(Tabs)]
    res = minimize_scalar(lambda w: -abs(top_transfer(w, par, c_top, n_modes)), bounds=(w0 - 1.5e-3, w0 + 1.5e-3),
                          method='bounded', options={'xatol': 1e-12})
    return res.x, -res.fun

def damping_ratio_half_power(w_n, T_peak, par=P0, c_top=0.0, n_modes=60):
    """Damping ratio from the half-power bandwidth of |T_w| (peak value / sqrt 2)."""
    fun = lambda w: abs(top_transfer(w, par, c_top, n_modes)) - T_peak / np.sqrt(2)
    w1, w2 = brentq(fun, w_n - 2e-3, w_n), brentq(fun, w_n, w_n + 2e-3)
    return (w2 - w1) / (2 * w_n), w1, w2

def damping_ratio_energy(w_n, par=P0, n_modes=60):
    """Damping ratio from the energy: radiated power / (2 omega_n * peak kinetic energy of pile and RNA) (OWN CHECK)."""
    sol = solve_frequency(w_n, par, n_modes=n_modes)
    s = np.linspace(0, par.L, 13001)
    Wf = fields(sol, s)[0]
    KE = 0.5 * w_n**2 * (trapz(par.m * np.abs(Wf)**2, s) + par.M_rna * abs(Wf[-1])**2)
    sw = np.linspace(0, par.h, 6001)
    _, _, f_rad = hydrodynamic_force(sol, sw)
    P_rad = -0.5 * trapz((f_rad * np.conj(1j * w_n * fields(sol, sw)[0])).real, sw)
    return P_rad / (2 * w_n * KE)

t0 = time.time()
w_n, T_peak = natural_frequency()
zeta_hp, w_lo, w_hi = damping_ratio_half_power(w_n, T_peak)
zeta_en = damping_ratio_energy(w_n)
print(f"natural frequency in the water: omega_n = {w_n:.6f} rad/s, f_n = {w_n / 2 / np.pi:.5f} Hz, T_n = {2 * np.pi / w_n:.3f} s ({time.time() - t0:.1f} s)")
print(f"peak of |T_w(H)| = {T_peak:.1f} m per m; half-power bandwidth {w_hi - w_lo:.3e} rad/s; damping ratio {zeta_hp:.3e} (half-power) and {zeta_en:.3e} (energy)")
print(f"time constant of the transient of one resonant component 1/(zeta omega_n) = {1 / (zeta_hp * w_n):.0f} s")




# %% 7. Verification (OWN CHECKS; none of these is in the slides)
checks = []   # (description, value, limit)

def check(description, value, limit):
    checks.append((description, float(value), limit))
    print(f"{'OK  ' if value <= limit else 'FAIL'} {description}: {value:.2e} (limit {limit:.0e})")

# (a) Hankel function of an imaginary argument, used for the evanescent modes
x = np.array([0.3, 1.0, 3.0, 8.0])
check("H1^(2)(-i x) = -(2/pi) K1(x): relative difference", np.max(np.abs(hankel2(1, -1j * x) / (-(2 / np.pi) * kv(1, x)) - 1)), 1e-12)

# (b) dry structure: the first three natural frequencies against the classical characteristic equation of a cantilever with a tip mass (J = 0)
mu = P0.M_rna / (P0.m * P0.L)
char = lambda xx: 1 + np.cos(xx) * np.cosh(xx) + mu * xx * (np.cos(xx) * np.sinh(xx) - np.sin(xx) * np.cosh(xx))
xs = np.linspace(0.5, 8.5, 4000); fx = char(xs)
roots = [brentq(char, xs[i], xs[i + 1]) for i in range(len(xs) - 1) if fx[i] * fx[i + 1] < 0][:3]
for xr in roots:
    w_class = (xr / P0.L)**2 * np.sqrt(P0.EI / P0.m)
    res = minimize_scalar(lambda w: np.log(solve_frequency(w, hydro=False).rcond), bracket=(0.97 * w_class, w_class, 1.03 * w_class), tol=1e-12)
    check(f"dry natural frequency {w_class / 2 / np.pi:.4f} Hz, closed-form solver against the classical equation: relative difference", abs(res.x - w_class) / w_class, 1e-5)

# (c) quasi-static limit: for a very low frequency the top displacement is that of a clamped cantilever under the wave force; the difference is the inertia, of order (omega/omega_n)^2
for om_s in (0.05, 0.02):
    hy = hydrodynamics(om_s, 60)
    s_ = np.linspace(0, P0.h, 20001)
    w_static = simpson(hy['Fw'] * np.cosh(hy['k1'] * s_) * s_**2 * (3 * P0.L - s_) / (6 * P0.EI), x=s_)
    check(f"quasi-static limit at omega = {om_s} rad/s: |T_w - static| / |static| divided by (omega/omega_n)^2", abs(top_transfer(om_s) - w_static) / abs(w_static) / (om_s / w_n)**2, 2.0)

# (d) slender limit: for a small cylinder (kR -> 0) the wave force goes to the inertia force of Morison with C_m = 2 (L15 slide 5 recalls Morison)
ps = Params(D=0.2)
for om_ in (0.6, 1.0):
    hy = hydrodynamics(om_, 40, ps)
    F_morison = 2 * ps.rho * np.pi * ps.R**2 * 1j * om_ * om_ / np.sinh(hy['k1'] * ps.h) * np.cosh(hy['k1'] * ps.h)   # rho C_m pi R^2 du/dt at s = h, u = omega eta cosh/sinh
    check(f"small cylinder (D = 0.2 m, omega = {om_}): wave force / Morison with C_m = 2, |ratio - 1|", abs(hy['Fw'] * np.cosh(hy['k1'] * ps.h) / F_morison - 1), 1e-3)

# (e) low-frequency limit of the reaction of the fluid: for uniform motion of the pile the added mass per unit length goes to rho pi R^2
om_ = 0.02
hy = hydrodynamics(om_, 200)
q = np.empty(200, dtype=complex); q[0] = np.sinh(hy['kn'][0] * P0.h) / hy['kn'][0]; q[1:] = np.sin(hy['kap'] * P0.h) / hy['kap']
F_rad_uniform = np.sum(hy['S'] / hy['N'] * q * q)                     # integral of f_rad over the depth for W = 1
check("added mass at omega -> 0 (0.02 rad/s) against rho pi R^2: relative difference", abs(F_rad_uniform.real / (om_**2 * P0.h) / (P0.rho * np.pi * P0.R**2) - 1), 1e-3)

# (f) energy balance: power of the wave force on the pile = power absorbed by the reaction of the fluid (radiation damping) = energy flux of the radiated wave
#     through a large circle (far field of L15 slide 13) + power of the dashpot, for unit wave amplitude
def power_balance(omega, n_modes=60, c_top=0.0):
    sol = solve_frequency(omega, n_modes=n_modes, c_top=c_top)
    s = np.linspace(0, P0.h, 6001)
    Wf = fields(sol, s)[0]
    f_tot, f_wave, f_rad = hydrodynamic_force(sol, s)
    V = 1j * omega * Wf
    P_wave = 0.5 * simpson((f_wave * np.conj(V)).real, x=s)
    P_rad = -0.5 * simpson((f_rad * np.conj(V)).real, x=s)
    hy = hydrodynamics(omega, n_modes)
    k1 = hy['k1']
    A1 = 1j * omega * simpson(Wf * np.cosh(k1 * s), x=s) / (k1 * hy['dH1'] * hy['N'][0])        # A_1^r of L15 slide 14
    cg = omega / (2 * k1) * (1 + 2 * k1 * P0.h / np.sinh(2 * k1 * P0.h))
    P_far = P0.rho * cg * omega**2 * abs(A1)**2 * np.cosh(k1 * P0.h)**2 / (g * k1)
    P_dash = 0.5 * c_top * omega**2 * abs(fields(sol, np.array([P0.L]))[0, 0])**2
    scale = 0.5 * simpson(np.abs(f_wave) * np.abs(V), x=s)           # size of the terms that cancel in P_wave (far below the resonance P is only 1e-6 of it)
    return P_wave, P_rad, P_far, P_dash, scale

for f_ in (0.07, 0.20, w_n / 2 / np.pi, 0.50):
    Pw_, Pr_, Pf_, _, sc_ = power_balance(2 * np.pi * f_)
    # the allowance 1e-11 * scale / P_wave is the rounding error of double precision on the unsigned terms (it is 1e-5 at 0.07 Hz, where P is a millionth of them)
    check(f"energy balance at {f_:.4f} Hz: |P_wave - P_rad| / P_wave", abs(Pw_ - Pr_) / Pw_, 1e-8 + 1e-11 * sc_ / Pw_)
    check(f"energy balance at {f_:.4f} Hz: |P_rad - P_far| / P_far", abs(Pr_ - Pf_) / Pf_, 1e-8)
Pw_, Pr_, _, Pd_, _ = power_balance(w_n, c_top=P0.c_aero)
check("energy balance with the dashpot of Question 2 at f_n: |P_wave - P_rad - P_dashpot| / P_dashpot", abs(Pw_ - Pr_ - Pd_) / Pd_, 1e-8)

# (g) the wave force written out with the formula of L16 slide 12 (J_1(-kR), A_1^s, H_1^(2)(kR)) against the compact form used above
def force_slide12(omega, p=P0):
    k = float(real_wavenumber(omega, p.h)); xk = k * p.R
    Phi = 1j * g / (omega * np.cosh(k * p.h))                           # Phi_inc for elevation amplitude 1
    H1 = jv(1, xk) - 1j * yv(1, xk); dH1 = (jv(0, xk) - 1j * yv(0, xk)) - H1 / xk
    A1s = 2j * Phi * 0.5 * (jv(0, xk) - jv(2, xk)) / dH1                # d(phi_inc + phi_s)/dr = 0 at r = R (OWN DERIVATION)
    return 1j * omega * p.rho * p.R * (Phi * 2j * np.pi * jv(1, -xk) + np.pi * A1s * H1) * np.cosh(k * p.h)
for f_ in (0.05, 0.10, 0.20, 0.30):
    om_ = 2 * np.pi * f_
    check(f"wave force of L16 slide 12 against the compact form at {f_} Hz: relative difference", abs(force_slide12(om_) / (hydrodynamics(om_, 5)['Fw'] * np.cosh(real_wavenumber(om_, P0.h) * P0.h)) - 1), 1e-10)

# (h) number of evanescent modes: T_w and the bending moment at the sea bed with 30 and 60 modes against 240 modes
for f_ in (0.10, 0.20, w_n / 2 / np.pi - 5e-4, 0.30, 0.50):
    om_ = 2 * np.pi * f_
    ref = fields(solve_frequency(om_, n_modes=240), np.array([0.0, P0.L]))
    for nm in (30, 60):
        fl = fields(solve_frequency(om_, n_modes=nm), np.array([0.0, P0.L]))
        check(f"{nm} modes against 240 modes at {f_:.4f} Hz: relative difference of T_w and T_M(sea bed)",
              max(abs(fl[0, 1] / ref[0, 1] - 1), abs(fl[2, 0] / ref[2, 0] - 1)), 1e-3 if nm == 30 else 1e-4)

# (i) finite-element model against the closed-form solution (T_w at the top and the bending moment at the sea bed and at the waterline)
for f_ in (0.02, 0.05, 0.10, 0.15, 0.20, 0.231, 0.30, 0.50, 0.74):
    om_ = 2 * np.pi * f_
    fl = fields(solve_frequency(om_), np.array([0.0, P0.h, P0.L]))
    sn, u = fe_response(om_)
    Mfe = fe_moment(sn, u)
    iw = int(np.argmin(np.abs(sn - P0.h)))
    d = max(abs(u[-2] / fl[0, 2] - 1), abs(Mfe[0] / (P0.EI * fl[2, 0]) - 1), abs(Mfe[iw] / (P0.EI * fl[2, 1]) - 1))
    check(f"finite elements against closed form at {f_} Hz: largest relative difference (top, sea bed, waterline)", d, 1e-4)
# at the resonance itself a tiny shift of the natural frequency of the finite-element model changes the peak (the peak is 3e-4 rad/s wide)
om_ = w_n
fl = fields(solve_frequency(om_), np.array([0.0, P0.L])); sn, u = fe_response(om_)
check("finite elements against closed form at f_n: relative difference of the top displacement (sharp peak)", abs(u[-2] / fl[0, 1] - 1), 5e-3)
print(f"verification: {sum(v <= lim for _, v, lim in checks)} of {len(checks)} checks passed")


# %% 8. Response to the wave field of Question 4a: superposition of the steady-state responses (L16 slide 3, L17 slide 5)
s_prof = np.arange(0.0, P0.L + 1e-9, 2.5)                 # sections at which the bending moment is evaluated [m above the sea bed]
t0 = time.time()
Tw_rec, TM_rec = transfer(omega_rec, P0, s_eval=s_prof)   # one solution per component
w_top = synthesise(Tw_rec * eta_hat, omega_rec, t)        # w(H, t) [m]
M_all = synthesise_many(TM_rec * eta_hat[:, None], omega_rec, t) / 1e6    # M(z, t) = E I W'' [MNm] for all sections
std_M, absmax_M = M_all.std(axis=0), np.abs(M_all).max(axis=0)
i_crit = int(np.argmax(std_M))                            # OWN INTERPRETATION: section most prone to fatigue = largest standard deviation of M
M_crit = M_all[:, i_crit]
print(f"{omega_rec.size} components solved and summed in {time.time() - t0:.1f} s; all finite: {bool(np.all(np.isfinite(Tw_rec)) and np.all(np.isfinite(w_top)))}")
print(f"top displacement w(H,t): std {w_top.std():.3f} m, largest |w| {np.abs(w_top).max():.3f} m (max {w_top.max():.3f}, min {w_top.min():.3f}), mean {w_top.mean():.1e} m")
print(f"most fatigue-prone section: s = {s_prof[i_crit]:.1f} m above the sea bed (z = {s_prof[i_crit] - P0.h:.1f} m); std M {std_M[i_crit]:.1f} MNm, "
      f"max {M_crit.max():.1f}, min {M_crit.min():.1f} MNm, largest |M| {absmax_M[i_crit]:.1f} MNm")
for s_ in (0.0, 12.5, 25.0, 50.0, 100.0):
    k_ = int(np.argmin(np.abs(s_prof - s_)))
    print(f"   std M at z = {s_prof[k_] - P0.h:6.1f} m: {std_M[k_]:6.1f} MNm")
print(f"std M is largest at the sea bed: {bool(np.all(std_M[1:] < std_M[0]))}; it decreases monotonically with height: {bool(np.all(np.diff(std_M) < 0))}")
up_w = zero_upcrossings(w_top - w_top.mean())
print(f"mean zero-upcrossing period of w(H,t): {(t[up_w[-1]] - t[up_w[0]]) / (len(up_w) - 1):.2f} s (T_n = {2 * np.pi / w_n:.2f} s; of the elevation {ref_4a[2][1]:.2f} s)")
low = omega_rec / 2 / np.pi < 0.18                         # components below 0.18 Hz (wave frequencies) and above (around the natural frequency)
w_wave = synthesise(Tw_rec * eta_hat * low, omega_rec, t)
M_wave = synthesise(TM_rec[:, i_crit] * eta_hat * low, omega_rec, t) / 1e6
print(f"components below 0.18 Hz: std w {w_wave.std():.4f} m and std M {M_wave.std():.1f} MNm; the others: std w {(w_top - w_wave).std():.3f} m and std M {(M_crit - M_wave).std():.1f} MNm")
j_near = int(np.argmin(np.abs(omega_rec - w_n)))
print(f"component nearest to omega_n: omega = {omega_rec[j_near]:.5f} rad/s ({omega_rec[j_near] / 2 / np.pi:.5f} Hz, intrinsic {W4a['f'][j_near]:.4f} Hz), "
      f"{(omega_rec[j_near] - w_n) * 1e3:+.2f} mrad/s from omega_n = {abs(omega_rec[j_near] - w_n) / (w_hi - w_lo):.1f} half-power bandwidths; a = {a[j_near] * 100:.2f} cm; "
      f"|T_w| = {abs(Tw_rec[j_near]):.2f}; amplitude of w from this component {a[j_near] * abs(Tw_rec[j_near]):.3f} m (at the exact peak: {a[j_near] * T_peak:.2f} m)")
print(f"spacing of the components near omega_n: {np.diff(omega_rec[j_near - 1:j_near + 2]) * 1e3} mrad/s (half-power bandwidth {(w_hi - w_lo) * 1e3:.2f} mrad/s)")


# %% 9. Continuous spectrum and sensitivity (OWN CHECK)
# The components of the record are 2.4 mrad/s apart (1/3600 Hz after the Doppler shift), the resonance is 0.28 mrad/s wide. The response of the
# record therefore depends on how the components happen to sample the peak. For comparison we also integrate |T|^2 E(f) df over the continuous JONSWAP spectrum.

def continuous_std(par=P0, c_top=0.0, n_modes=60, U=1.5, Hm0=7.0, Tp=10.0, gamma=3.3, d_fine=1e-5, band=0.012, d_coarse=2e-3):
    """Standard deviation of w(H,t) [m] and of M at the sea bed [MNm] for the continuous JONSWAP spectrum: integral of |T|^2 E df with the frequency at the structure omega = sigma + k U."""
    w_nat, _ = natural_frequency(par, n_modes, c_top)
    sig_n = brentq(lambda sg: sg + float(real_wavenumber(sg, par.h)) * U - w_nat, 0.05, 6.0)
    coarse = np.arange(2 * np.pi / 3600, 2 * np.pi * 5 / Tp, d_coarse)
    fine = np.arange(sig_n - band, sig_n + band, d_fine)
    sig = np.unique(np.concatenate((coarse[(coarse < sig_n - band) | (coarse > sig_n + band)], fine)))
    f = sig / 2 / np.pi
    om = sig + real_wavenumber(sig, par.h) * U
    E = jonswap(f, Hm0, Tp, gamma)
    Tw_, TMb_ = np.empty(sig.size, dtype=complex), np.empty(sig.size, dtype=complex)
    for i, w_ in enumerate(om):
        fl = fields(solve_frequency(w_, par, n_modes=n_modes, c_top=c_top), np.array([0.0, par.L]))
        TMb_[i], Tw_[i] = par.EI * fl[2, 0], fl[0, 1]
    return np.sqrt(trapz(np.abs(Tw_)**2 * E, f)), np.sqrt(trapz(np.abs(TMb_)**2 * E, f)) / 1e6

def record_stats(par=P0, U=1.5, n_modes=60):
    """The same statistics for the discrete record (seed 42, U as given): std and largest |value| of w(H,t) and of M at the sea bed."""
    Wf = wave_field_Q4a(U_cur=U)
    eh = Wf['a'] * np.exp(-1j * Wf['alpha'])
    Tw_, TM_ = transfer(Wf['omega'], par, n_modes=n_modes)
    w_ = synthesise(Tw_ * eh, Wf['omega'], Wf['t']); M_ = synthesise(TM_[:, 0] * eh, Wf['omega'], Wf['t']) / 1e6
    return w_.std(), np.abs(w_).max(), M_.std(), np.abs(M_).max()

t0 = time.time()
sw_c, sM_c = continuous_std()
sw_c2, sM_c2 = continuous_std(d_fine=5e-6, band=0.024, d_coarse=1e-3)
check("continuous spectrum: std w with half the spacing and twice the band, relative difference", abs(sw_c2 / sw_c - 1), 5e-3)
check("continuous spectrum: std M with half the spacing and twice the band, relative difference", abs(sM_c2 / sM_c - 1), 5e-3)
print(f"continuous JONSWAP spectrum: std w = {sw_c:.3f} m, std M(sea bed) = {sM_c:.1f} MNm ({time.time() - t0:.0f} s); record of Question 4a: {w_top.std():.3f} m and {M_all[:, 0].std():.1f} MNm")

cases = [("reference", P0, 1.5),
         ("no current (U = 0)", P0, 0.0),
         ("E = 200 GPa", replace(P0, E=200e9), 1.5),
         ("E = 220 GPa", replace(P0, E=220e9), 1.5),
         ("J = 1.1e7 kg m^2 (OWN CHOICE: M r^2 with r = 5 m)", replace(P0, J_rna=1.1e7), 1.5)]
sens_rows = []
print(f"{'case':52s} {'f_n [Hz]':>9s} | {'record: std w':>13s} {'max|w|':>7s} {'std M':>7s} {'max|M|':>7s} | {'continuous: std w':>17s} {'std M':>7s}")
for name, par, U_ in cases:
    wn_, _ = natural_frequency(par)
    rs = record_stats(par, U_)
    cs = continuous_std(par, U=U_)
    sens_rows.append((name, wn_ / 2 / np.pi) + tuple(rs) + tuple(cs))
    print(f"{name:52s} {wn_ / 2 / np.pi:9.5f} | {rs[0]:13.3f} {rs[1]:7.3f} {rs[2]:7.1f} {rs[3]:7.1f} | {cs[0]:17.3f} {cs[1]:7.1f}")
print(f"sensitivity done in {time.time() - t0:.0f} s")


# %% 10. Figures (drawn at their printed size in the report: 0.9 * textwidth = 6.02 in, text 7-9 pt)
STYLE = {'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
         'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False,
         'axes.grid': True, 'grid.alpha': 0.3, 'axes.linewidth': 0.8, 'lines.linewidth': 1.0,
         'xtick.direction': 'out', 'ytick.direction': 'out', 'pdf.fonttype': 42, 'ps.fonttype': 42}
C_MAIN, C_REF = 'C0', '0.35'

def figure_timeseries(t, w_top, M_crit, half_window=30.0):
    """Top displacement and bending moment of the section most prone to fatigue over the 3600 s of the record, with a zoom on the largest response."""
    i_max = int(np.argmax(np.abs(w_top)))
    t0_ = min(max(t[i_max] - half_window, 0.0), t[-1] - 2 * half_window)
    t1_ = t0_ + 2 * half_window
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.02, 4.0))
        gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1.0], left=0.105, right=0.985, top=0.895, bottom=0.105, wspace=0.05, hspace=0.50)
        ax_w, ax_wz = fig.add_subplot(gs[0, 0]), None
        ax_wz = fig.add_subplot(gs[0, 1], sharey=ax_w)
        ax_m = fig.add_subplot(gs[1, 0], sharex=ax_w)
        ax_mz = fig.add_subplot(gs[1, 1], sharex=ax_wz, sharey=ax_m)
        for ax_full, ax_zoom, y, lab in ((ax_w, ax_wz, w_top, r'$w(H,t)$ [m]'), (ax_m, ax_mz, M_crit, r'$M(-h,t)$ [MNm]')):
            ax_full.plot(t, y, lw=0.35, color=C_MAIN)
            ax_full.axvspan(t0_, t1_, color='0.6', alpha=0.45, lw=0)
            ax_zoom.plot(t, y, lw=0.9, color=C_MAIN)
            ax_full.set_ylabel(lab)
            ax_full.set_xlim(0, t[-1])
            ax_zoom.set_xlim(t0_, t1_)
            ax_zoom.tick_params(labelleft=False)
        ax_m.set_xlabel(r'$t$ [s]'); ax_mz.set_xlabel(r'$t$ [s]')
        ax_w.tick_params(labelbottom=False); ax_wz.tick_params(labelbottom=False)
        ax_w.set_title('Displacement of the top, $z = H$'); ax_wz.set_title('Shaded part enlarged')
        ax_m.set_title('Bending moment at the sea bed, $z = -h$'); ax_mz.set_title('Shaded part enlarged')
        ylim_w = 1.08 * np.abs(w_top).max(); ylim_m = 1.08 * np.abs(M_crit).max()
        ax_w.set_ylim(-ylim_w, ylim_w); ax_m.set_ylim(-ylim_m, ylim_m)
        for ax, letter in ((ax_w, 'a'), (ax_m, 'b')):
            ax.text(-0.15, 1.10, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
    return fig

def figure_transfer(omega_rec, Tw_rec, w_n, T_peak, s_prof, std_M, par=P0):
    """Transfer function of the top displacement, a zoom around the first natural frequency with the wave components of the record, and the standard deviation of M along the structure."""
    f_n = w_n / 2 / np.pi
    f_fine = np.unique(np.concatenate((np.linspace(0.004, 0.50, 1500), f_n + np.linspace(-2.5e-3, 2.5e-3, 2501))))
    T_fine = np.array([abs(top_transfer(2 * np.pi * f_)) for f_ in f_fine])
    f_rec = omega_rec / 2 / np.pi
    j = int(np.argmin(np.abs(omega_rec - w_n)))                 # component nearest to the natural frequency
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.02, 2.55))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 0.95], left=0.085, right=0.985, top=0.86, bottom=0.185, wspace=0.40)
        ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))
        ax1.semilogy(f_fine, T_fine, color=C_MAIN, lw=0.9)
        ax1.set_xlim(0, 0.5); ax1.set_ylim(1e-4, 2e2)
        ax1.set_xlabel(r'$f$ [Hz]'); ax1.set_ylabel(r'$|T_w|$ [m per m]')
        ax1.set_title('Top displacement')
        sel = np.abs(f_fine - f_n) <= 2.5e-3
        ax2.plot(f_fine[sel] * 1e3, T_fine[sel], color=C_MAIN, lw=0.9)
        sel_c = np.abs(f_rec - f_n) <= 2.5e-3
        ax2.plot(f_rec[sel_c] * 1e3, np.abs(Tw_rec)[sel_c], 'o', ms=3, color=C_REF, markeredgewidth=0, zorder=3)
        ax2.set_xlim((f_n - 2.5e-3) * 1e3, (f_n + 2.5e-3) * 1e3); ax2.set_ylim(0, 1.12 * T_peak)
        ax2.set_xlabel(r'$f$ [mHz]'); ax2.set_ylabel(r'$|T_w|$ [m per m]')
        ax2.set_title('Around $f_n$')
        ax2.annotate(f'{T_peak:.0f}', xy=(f_n * 1e3, T_peak), xytext=(5, -2), textcoords='offset points', fontsize=8, va='center')
        ax2.annotate(f'{abs(Tw_rec[j]):.1f}', xy=(f_rec[j] * 1e3, abs(Tw_rec[j])), xytext=(5, 2), textcoords='offset points', fontsize=8, va='center', color=C_REF)
        ax2.annotate('wave\ncomponents', xy=(f_rec[j + 2] * 1e3, abs(Tw_rec[j + 2])), xytext=((f_n + 2.4e-3) * 1e3, 0.28 * T_peak), fontsize=8, color=C_REF,
                     ha='right', va='bottom', arrowprops=dict(arrowstyle='-', color=C_REF, lw=0.6))
        z = s_prof - par.h
        ax3.plot(std_M, z, color=C_MAIN, lw=1.2)
        ax3.plot(std_M[0], z[0], 'o', ms=4, color=C_MAIN)
        ax3.axhline(0, color='0.4', lw=0.8, ls=':')
        ax3.set_xlim(0, 1.15 * std_M.max()); ax3.set_ylim(-par.h - 3, par.H + 2)
        ax3.set_xlabel('std. dev. of $M$ [MNm]'); ax3.set_ylabel(r'$z$ [m]')
        ax3.set_title('Along the structure')
        ax3.text(0.97 * std_M[0], z[0] + 5.0, f'{std_M[0]:.0f}', fontsize=8, ha='left', va='bottom')
        ax3.text(0.03 * ax3.get_xlim()[1], 2.0, 'still water', fontsize=7, color='0.4', ha='left', va='bottom')
        for ax, letter in ((ax1, 'a'), (ax2, 'b'), (ax3, 'c')):
            ax.text(-0.27, 1.07, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
    return fig

# Methods: q1_timeseries.pdf
# 1. The 1800 components of the record of Question 4a (seed 42, Doppler-shifted frequencies) are each treated as a regular wave in still water.
# 2. For every component the steady-state response of the whole structure is solved with the radiation-diffraction model (clamped at the sea bed, RNA of 450 t at the top, no damping except radiation).
# 3. The complex responses are multiplied by the complex wave amplitudes and summed in time (3600 s, step 0.25 s): top displacement, and bending moment E I W'' at the sea bed.
# 4. The sea bed is the section with the largest standard deviation of the bending moment along the structure (Figure q1_transfer.pdf, panel c).
# 5. The grey band marks the 60 s that are shown enlarged at the right, centred on the largest displacement.
fig_ts = figure_timeseries(t, w_top, M_crit)
fig_ts.savefig(OUT / "q1_timeseries.pdf")
# Methods: q1_transfer.pdf
# 1. Panel a: transfer function T_w = top displacement per metre of wave amplitude, from the same model, on a frequency grid of 1500 values between 4 mHz and 0.5 Hz (log scale).
# 2. Panel b: enlargement within 2.5 mHz of the first natural frequency f_n (2501 frequencies); the dots are the frequencies of the wave components of the record (absolute frequency at the structure) at the value of T_w there.
# 3. Panel c: standard deviation over the 3600 s record of the bending moment at 53 sections from the sea bed (z = -h) to the top; the dot marks the largest value (sea bed).
fig_tf = figure_transfer(omega_rec, Tw_rec, w_n, T_peak, s_prof, std_M)
fig_tf.savefig(OUT / "q1_transfer.pdf")
plt.close(fig_ts); plt.close(fig_tf)


# %% 11. Numbers that the report text uses
print("\n--- numbers for the report text ---")
print(f"EI = {P0.EI:.3e} N m2, m = {P0.m:.0f} kg/m (steel), added mass of the water rho pi R^2 = {P0.rho * np.pi * P0.R**2:.0f} kg/m, A = {P0.A:.3f} m2, I = {P0.I:.3f} m4")
print(f"f_n = {w_n / 2 / np.pi:.4f} Hz, T_n = {2 * np.pi / w_n:.2f} s, peak |T_w| = {T_peak:.1f}, zeta = {zeta_hp:.2e} (half-power) / {zeta_en:.2e} (energy), bandwidth {(w_hi - w_lo) * 1e3:.2f} mrad/s")
print(f"w(H,t): std {w_top.std():.2f} m, largest |w| {np.abs(w_top).max():.2f} m; M(-h,t): std {M_crit.std():.0f} MNm, largest |M| {np.abs(M_crit).max():.0f} MNm")
print(f"continuous spectrum: std w {sw_c:.2f} m, std M {sM_c:.0f} MNm; all checks passed: {all(v <= lim for _, v, lim in checks)}")


