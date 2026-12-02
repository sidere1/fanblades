"""
BEM inverse simplifie pour un ventilateur de plafond.
 
Entree polaire attendue (une ligne par Reynolds) :
    Re,alpha_optim,cl,cd
 
Les colonnes alpha_optim, cl et cd sont interpolees en fonction de log(Re).
Le modele calcule une geometrie de pale pour une vitesse induite axiale
et une puissance mecanique disponible donnees.
 
IMPORTANT :
- Modele stationnaire, axial, sans pre-rotation amont.
- Induction tangentielle incluse.
- Pertes de bout et de pied de pale par facteur de Prandtl.
- Pas de correction de decrochage dynamique, de bruit, ni de CFD 3D.
- La puissance moteur indiquee par le fabricant est electrique : le rendement
  moteur/variateur doit etre renseigne pour obtenir une limite a l'arbre.
"""
 
from dataclasses import dataclass
from pathlib import Path
import warnings
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
 
 
# ============================================================
# 1. PARAMETRES DU VENTILATEUR ET DU MODELE
# ============================================================
 
@dataclass
class Fan:
    diameter: float = 1.0668          # m, a confirmer par mesure
    hub_radius: float = 0.100         # m, a confirmer par mesure
    blades: int = 5
    rpm: float = 150.0                # tr/min, a mesurer
 
    rho: float = 1.20                 # kg/m3
    nu: float = 1.50e-5               # m2/s
 
    n_sections: int = 40
 
    motor_electrical_power: float = 30.0  # W, valeur annoncee
    drive_efficiency: float = 0.75         # hypothese, a mesurer/identifier
 
    # Bornes de recherche de la vitesse induite axiale
    vi_min: float = 0.03             # m/s
    vi_max: float = 1.50             # m/s
 
    # Parametres numeriques
    max_section_iterations: int = 500
    tolerance: float = 1.0e-5
    relaxation: float = 0.25
 
    @property
    def R(self):
        return self.diameter / 2.0
 
    @property
    def omega(self):
        return 2.0 * np.pi * self.rpm / 60.0
 
    @property
    def annulus_area(self):
        return np.pi * (self.R**2 - self.hub_radius**2)
 
    @property
    def shaft_power_limit(self):
        return self.motor_electrical_power * self.drive_efficiency
 
    def validate(self):
        if self.diameter <= 0 or self.hub_radius < 0:
            raise ValueError("Diametre positif et rayon de moyeu >= 0 requis.")
        if self.hub_radius >= self.R:
            raise ValueError("Le rayon du moyeu doit etre inferieur au rayon externe.")
        if self.blades < 1 or self.rpm <= 0:
            raise ValueError("Nombre de pales et RPM doivent etre positifs.")
        if self.n_sections < 5:
            raise ValueError("Utiliser au moins 5 sections radiales.")
        if not (0 < self.drive_efficiency <= 1):
            raise ValueError("drive_efficiency doit etre dans ]0, 1].")
 
 
# ============================================================
# 2. POLAIRE : UNE LIGNE PAR REYNOLDS
# ============================================================
 
class PolarDatabase:
    """
    Lit un CSV de format :
        Re,alpha_optim,cl,cd
 
    Une ligne correspond a un Reynolds. Les trois grandeurs
    aerodynamiques sont interpolees lineairement en log10(Re).
    Aucune extrapolation n'est autorisee.
    """
 
    REQUIRED_COLUMNS = {"Re", "alpha_optim", "cl", "cd"}
 
    def __init__(self, filename):
        df = pd.read_csv(filename)
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"Colonnes absentes du CSV : {sorted(missing)}. "
                "Attendu : Re,alpha_optim,cl,cd"
            )
 
        df = df[list(self.REQUIRED_COLUMNS)].copy()
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        df = df.sort_values("Re").drop_duplicates("Re")
 
        if len(df) < 2:
            raise ValueError("Il faut au moins deux valeurs distinctes de Reynolds.")
        if (df["Re"] <= 0).any():
            raise ValueError("Tous les Reynolds doivent etre strictement positifs.")
        if (df["cd"] <= 0).any():
            raise ValueError("Tous les coefficients cd doivent etre strictement positifs.")
 
        self.Re = df["Re"].to_numpy(dtype=float)
        self.log_Re = np.log10(self.Re)
        self.alpha = df["alpha_optim"].to_numpy(dtype=float)
        self.cl = df["cl"].to_numpy(dtype=float)
        self.cd = df["cd"].to_numpy(dtype=float)
 
    def coefficients(self, Re):
        Re = float(Re)
        if not (self.Re[0] <= Re <= self.Re[-1]):
            raise ValueError(
                f"Re local = {Re:.0f} hors domaine des polaires "
                f"[{self.Re[0]:.0f}, {self.Re[-1]:.0f}]. "
                "Etendre les polaires : pas d'extrapolation automatique."
            )
 
        x = np.log10(Re)
        alpha = np.interp(x, self.log_Re, self.alpha)
        cl = np.interp(x, self.log_Re, self.cl)
        cd = np.interp(x, self.log_Re, self.cd)
 
        if cl <= 0:
            raise ValueError(f"cl doit etre positif au Reynolds {Re:.0f}.")
        return alpha, cl, cd
 
 
# ============================================================
# 3. PERTES DE PRANDTL AU PIED ET AU BOUT
# ============================================================
 
def prandtl_loss(r, R, Rh, B, phi):
    """
    Facteur combine pied + bout de pale.
    Les sections sont placees au centre des cellules, donc r != Rh et r != R.
    """
    sin_phi = max(abs(np.sin(phi)), 1.0e-6)
 
    f_tip = (B / 2.0) * (R - r) / (r * sin_phi)
    F_tip = (2.0 / np.pi) * np.arccos(
        np.clip(np.exp(-f_tip), 0.0, 1.0)
    )
 
    if Rh > 0:
        f_root = (B / 2.0) * (r - Rh) / (Rh * sin_phi)
        F_root = (2.0 / np.pi) * np.arccos(
            np.clip(np.exp(-f_root), 0.0, 1.0)
        )
    else:
        F_root = 1.0
 
    return max(float(F_tip * F_root), 1.0e-3)
 
 
# ============================================================
# 4. RESOLUTION LOCALE D'UNE SECTION
# ============================================================
 
def calculate_section(r, vi, fan, polar):
    """
    BEM inverse local en stationnaire, avec induction axiale vi
    et induction tangentielle w.
 
    Equations de quantite de mouvement (V_inf = 0) :
        dT/dr = 4*pi*rho*F*r*vi^2
        dQ/dr = 4*pi*rho*F*r^2*vi*w
 
    Equations elementaires :
        dT/dr = B*q*c*(CL*cos(phi) - CD*sin(phi))
        dQ/dr = B*q*c*r*(CL*sin(phi) + CD*cos(phi))
 
    L'angle alpha est fourni par la polaire optimisée au Reynolds local.
    """
 
    B = fan.blades
    rho = fan.rho
    omega = fan.omega
    Rh = fan.hub_radius
    R = fan.R
 
    # Initialisation du couplage Re <-> coefficients <-> induction tangentielle
    Re = np.sqrt(polar.Re[0] * polar.Re[-1])
    w = 0.0
    relax = fan.relaxation
 
    def solve_swirl(vi_local, r_local, cl_local, cd_local):
        """
        Resout l'equilibre de moment cinetique par recherche d'une racine.
        Une iteration fixe w = f(w) peut diverger pres du moyeu ; une
        recherche encadree est plus robuste.
        """
        w_max = omega * r_local * (1.0 - 1.0e-7)
        grid = np.linspace(0.0, w_max, 300)
 
        def residual(w_local):
            vt_rel = omega * r_local - w_local
            phi_local = np.arctan2(vi_local, vt_rel)
            cax_local = (
                cl_local * np.cos(phi_local)
                - cd_local * np.sin(phi_local)
            )
            ctan_local = (
                cl_local * np.sin(phi_local)
                + cd_local * np.cos(phi_local)
            )
            if cax_local <= 0.0:
                return np.nan
            return w_local - vi_local * ctan_local / cax_local
 
        vals = np.array([residual(x) for x in grid])
        brackets = []
        for k in range(len(grid) - 1):
            if np.isfinite(vals[k]) and np.isfinite(vals[k + 1]):
                if vals[k] == 0 or vals[k] * vals[k + 1] < 0:
                    brackets.append((grid[k], grid[k + 1]))
 
        if not brackets:
            raise RuntimeError(
                f"Aucune solution physique d'induction tangentielle "
                f"a r={r_local:.3f} m, vi={vi_local:.3f} m/s."
            )
 
        lo, hi = brackets[0]
        flo = residual(lo)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            fm = residual(mid)
            if abs(fm) < 1.0e-9 or (hi - lo) < 1.0e-9:
                return mid
            if flo * fm <= 0:
                hi = mid
            else:
                lo = mid
                flo = fm
        return 0.5 * (lo + hi)
 
    converged = False
 
    for iteration in range(fan.max_section_iterations):
        alpha_deg, cl, cd = polar.coefficients(Re)
 
        # Induction tangentielle obtenue par resolution encadree
        w = solve_swirl(vi, r, cl, cd)
 
        tangential_relative = omega * r - w
        phi = np.arctan2(vi, tangential_relative)
        W = np.hypot(vi, tangential_relative)
        F = prandtl_loss(r, R, Rh, B, phi)
        q = 0.5 * rho * W**2
 
        cax = cl * np.cos(phi) - cd * np.sin(phi)
        ctan = cl * np.sin(phi) + cd * np.cos(phi)
 
        dT_momentum = 4.0 * np.pi * rho * F * r * vi**2
        chord = dT_momentum / (B * q * cax)
 
        if chord <= 0 or not np.isfinite(chord):
            raise RuntimeError(f"Corde non physique a r={r:.3f} m.")
 
        Re_new = W * chord / fan.nu
 
        if abs(Re_new - Re) / max(Re, 1.0) < fan.tolerance:
            Re = Re_new
            converged = True
            break
 
        Re = (1.0 - relax) * Re + relax * Re_new
 
    if not converged:
        raise RuntimeError(
            f"Non-convergence du couplage Reynolds a r={r:.3f} m. "
            "Verifier le domaine des polaires et les parametres."
        )
 
    # Recalcul final coherent avec le Reynolds converge
    alpha_deg, cl, cd = polar.coefficients(Re)
 
    w = solve_swirl(vi, r, cl, cd)
 
    tangential_relative = omega * r - w
    phi = np.arctan2(vi, tangential_relative)
    W = np.hypot(vi, tangential_relative)
    F = prandtl_loss(r, R, Rh, B, phi)
    q = 0.5 * rho * W**2
 
    cax = cl * np.cos(phi) - cd * np.sin(phi)
    ctan = cl * np.sin(phi) + cd * np.cos(phi)
 
    dT_momentum = 4.0 * np.pi * rho * F * r * vi**2
    chord = dT_momentum / (B * q * cax)
 
    # Derniere mise en coherence Re <-> polaires <-> corde.
    # Quelques iterations supplementaires limitent le decalage entre le
    # Reynolds utilise pour interpoler la polaire et celui de la corde finale.
    for _ in range(30):
        alpha_final, cl_final, cd_final = polar.coefficients(Re)
        w = solve_swirl(vi, r, cl_final, cd_final)
        tangential_relative = omega * r - w
        phi = np.arctan2(vi, tangential_relative)
        W = np.hypot(vi, tangential_relative)
        F = prandtl_loss(r, R, Rh, B, phi)
        q = 0.5 * rho * W**2
        cax = cl_final * np.cos(phi) - cd_final * np.sin(phi)
        chord = (4.0 * np.pi * rho * F * r * vi**2) / (B * q * cax)
        Re_new = W * chord / fan.nu
        if abs(Re_new - Re) / max(Re, 1.0) < fan.tolerance:
            Re = Re_new
            break
        Re = 0.5 * Re + 0.5 * Re_new
 
    alpha_final, cl_final, cd_final = polar.coefficients(Re)
    w = solve_swirl(vi, r, cl_final, cd_final)
    tangential_relative = omega * r - w
    phi = np.arctan2(vi, tangential_relative)
    W = np.hypot(vi, tangential_relative)
    F = prandtl_loss(r, R, Rh, B, phi)
    q = 0.5 * rho * W**2
    cax = cl_final * np.cos(phi) - cd_final * np.sin(phi)
    ctan = cl_final * np.sin(phi) + cd_final * np.cos(phi)
    chord = (4.0 * np.pi * rho * F * r * vi**2) / (B * q * cax)
    Re_final = W * chord / fan.nu
    theta_deg = np.degrees(phi) + alpha_final
 
    dT_blade = B * q * chord * (
        cl_final * np.cos(phi) - cd_final * np.sin(phi)
    )
    dQ_blade = B * q * chord * r * (
        cl_final * np.sin(phi) + cd_final * np.cos(phi)
    )
 
    dQ_momentum = 4.0 * np.pi * rho * F * r**2 * vi * w
 
    return {
        "r": r,
        "chord": chord,
        "alpha": alpha_final,
        "theta": theta_deg,
        "phi": np.degrees(phi),
        "CL": cl_final,
        "CD": cd_final,
        "LD": cl_final / cd_final,
        "Re": Re_final,
        "W": W,
        "vi": vi,
        "w": w,
        "F": F,
        "dT_dr": dT_blade,
        "dT_momentum": dT_momentum,
        "dQ_dr": dQ_blade,
        "dQ_momentum": dQ_momentum,
        "thrust_residual": dT_blade - dT_momentum,
        "torque_residual": dQ_blade - dQ_momentum,
    }
 
 
# ============================================================
# 5. CALCUL DU ROTOR POUR UNE VITESSE INDUITE DONNEE
# ============================================================
 
def calculate_rotor(vi, fan, polar):
    dr = (fan.R - fan.hub_radius) / fan.n_sections
    r_values = fan.hub_radius + (
        np.arange(fan.n_sections) + 0.5
    ) * dr
 
    sections = [
        calculate_section(r, vi, fan, polar)
        for r in r_values
    ]
 
    results = {
        key: np.array([section[key] for section in sections])
        for key in sections[0]
    }
 
    results["dr"] = dr
    results["vi_design"] = vi
    results["thrust"] = np.sum(results["dT_dr"] * dr)
    results["torque"] = np.sum(results["dQ_dr"] * dr)
    results["power"] = results["torque"] * fan.omega
    results["flow_disk"] = fan.annulus_area * vi
    results["flow_m3_h"] = results["flow_disk"] * 3600.0
 
    return results
 
 
# ============================================================
# 6. RECHERCHE DE LA VITESSE INDUITE SOUS CONTRAINTE DE PUISSANCE
# ============================================================
 
def optimize_for_power(fan, polar, scan_points=25, bisection_iterations=35):
    """
    Recherche la plus grande vitesse induite dont la puissance a l'arbre
    reste inferieure ou egale a la limite mecanique estimee.
 
    La recherche par balayage identifie un intervalle de franchissement,
    puis une dichotomie affine la solution.
    """
 
    vi_values = np.linspace(fan.vi_min, fan.vi_max, scan_points)
    evaluated = []
 
    for vi in vi_values:
        try:
            result = calculate_rotor(vi, fan, polar)
            evaluated.append((vi, result))
        except (ValueError, RuntimeError) as exc:
            warnings.warn(f"Point vi={vi:.3f} m/s ignore : {exc}")
 
    if len(evaluated) < 2:
        raise RuntimeError(
            "Pas assez de points calculables. Verifier le domaine des polaires."
        )
 
    feasible = [
        (vi, res) for vi, res in evaluated
        if res["power"] <= fan.shaft_power_limit
    ]
 
    if not feasible:
        raise RuntimeError(
            "Même la plus faible vitesse induite testee depasse la puissance "
            "mecanique disponible. Augmenter vi_min ou revoir les entrees."
        )
 
    best_vi, best_result = max(feasible, key=lambda item: item[0])
 
    higher = [
        (vi, res) for vi, res in evaluated
        if vi > best_vi and res["power"] > fan.shaft_power_limit
    ]
 
    if not higher:
        warnings.warn(
            "La puissance limite n'est pas atteinte dans la plage vi testee. "
            "Le resultat est limite par vi_max."
        )
        return best_result
 
    upper_vi, _ = min(higher, key=lambda item: item[0])
    lower_vi = best_vi
 
    for _ in range(bisection_iterations):
        mid_vi = 0.5 * (lower_vi + upper_vi)
        mid_result = calculate_rotor(mid_vi, fan, polar)
 
        if mid_result["power"] <= fan.shaft_power_limit:
            lower_vi = mid_vi
            best_result = mid_result
        else:
            upper_vi = mid_vi
 
    return best_result
