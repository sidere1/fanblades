import numpy as np 
import matplotlib.pyplot as plt 


# ============================================================
# 7. RAPPORT TEXTE
# ============================================================
 
def print_results(fan, results):
    print("\n========== RESULTATS BEM INVERSE ==========")
    print(f"Diametre rotor                 : {fan.diameter:.4f} m")
    print(f"Rayon moyeu                    : {fan.hub_radius:.4f} m")
    print(f"Nombre de pales                : {fan.blades}")
    print(f"Vitesse de rotation            : {fan.rpm:.1f} tr/min")
    print(f"Vitesse angulaire              : {fan.omega:.4f} rad/s")
    print(f"Puissance electrique nominale  : {fan.motor_electrical_power:.2f} W")
    print(f"Rendement moteur/variateur     : {fan.drive_efficiency:.3f}")
    print(f"Puissance mecanique limitee   : {fan.shaft_power_limit:.2f} W")
    print(f"Vitesse induite axiale         : {results['vi_design']:.4f} m/s")
    print(f"Debit au disque estime         : {results['flow_m3_h']:.1f} m3/h")
    print(f"Poussee estimee                : {results['thrust']:.3f} N")
    print(f"Couple estime                  : {results['torque']:.3f} N.m")
    print(f"Puissance arbre estimee        : {results['power']:.2f} W")
    print(f"Max |residu poussee|           : "
          f"{np.max(np.abs(results['thrust_residual'])):.3e} N/m")
    print(f"Max |residu couple|            : "
          f"{np.max(np.abs(results['torque_residual'])):.3e} N.m/m")
 
    print("\n r (m) | corde (mm) | theta (deg) | alpha (deg) | Re | CL | CD")
    for i in range(len(results["r"])):
        print(
            f"{results['r'][i]:6.3f} | "
            f"{results['chord'][i]*1000:10.2f} | "
            f"{results['theta'][i]:11.3f} | "
            f"{results['alpha'][i]:11.3f} | "
            f"{results['Re'][i]:.0f} | "
            f"{results['CL'][i]:.4f} | "
            f"{results['CD'][i]:.4f}"
        )
 
 
# ============================================================
# 8. VISUALISATIONS
# ============================================================
 
def plot_results(fan, results, thickness_ratio=0.12):
    r = results["r"]
    c = results["chord"]
    theta = results["theta"]
 
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
 
    # Vue en plan : rayon vertical, corde tangentielle
    ax = axes[0, 0]
    ax.fill_betweenx(r, -c / 2, c / 2, alpha=0.25)
    ax.plot(-c / 2, r, label="Bord d'attaque (convention)")
    ax.plot(c / 2, r, label="Bord de fuite (convention)")
    ax.plot(np.zeros_like(r), r, "--", label="Ligne de reference")
    ax.set_xlabel("Coordonnee tangentielle (m)")
    ax.set_ylabel("Rayon r (m)")
    ax.set_title("Planform simplifie de la pale")
    ax.legend()
    ax.grid(True)
 
    # Corde
    ax = axes[0, 1]
    ax.plot(r, c * 1000, marker="o")
    ax.set_xlabel("Rayon r (m)")
    ax.set_ylabel("Corde (mm)")
    ax.set_title("Distribution radiale de corde")
    ax.grid(True)
 
    # Calage
    ax = axes[1, 0]
    ax.plot(r, theta, marker="o", label="Angle geometrique theta")
    ax.plot(r, results["alpha"], "--", label="Incidence alpha")
    ax.plot(r, results["phi"], ":", label="Angle d'inflow phi")
    ax.set_xlabel("Rayon r (m)")
    ax.set_ylabel("Angle (deg)")
    ax.set_title("Distribution angulaire")
    ax.legend()
    ax.grid(True)
 
    # Reynolds
    ax = axes[1, 1]
    ax.plot(r, results["Re"], marker="o")
    ax.set_xlabel("Rayon r (m)")
    ax.set_ylabel("Reynolds")
    ax.set_title("Distribution du Reynolds")
    ax.grid(True)
 
    plt.tight_layout()
    plt.show()
 
    # Epaisseur indicative, selon un ratio constant
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(r, c * 1000, label="Corde")
    ax.plot(r, c * thickness_ratio * 1000,
            label=f"Epaisseur indicative ({thickness_ratio:.0%} corde)")
    ax.set_xlabel("Rayon r (m)")
    ax.set_ylabel("Dimension (mm)")
    ax.set_title("Dimensions caracteristiques des sections")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()
 
 
def plot_hub_tip_sections(results, thickness_ratio=0.12):
    """
    Affiche les sections de reference au premier et dernier centre de cellule.
    La section est representee par un profil symetrique d'epaisseur relative
    constante : ce dessin est illustratif, pas la geometrie NACA reelle.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.linspace(0.0, 1.0, 150)
 
    # Distribution d'epaisseur symetrique de type NACA 00xx, approximation
    yt_unit = 5 * thickness_ratio * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )
 
    for idx, label in [(0, "Proche moyeu"), (-1, "Proche tip")]:
        chord = results["chord"][idx]
        theta = np.radians(results["theta"][idx])
 
        xp = x * chord
        yp = yt_unit * chord
 
        # Rotation de la section dans le plan tangentiel-axial
        x_upper = xp * np.cos(theta) - yp * np.sin(theta)
        z_upper = xp * np.sin(theta) + yp * np.cos(theta)
        x_lower = xp * np.cos(theta) + yp * np.sin(theta)
        z_lower = xp * np.sin(theta) - yp * np.cos(theta)
 
        ax.plot(x_upper, z_upper, label=f"{label} - extrados")
        ax.plot(x_lower, z_lower, label=f"{label} - intrados")
 
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Direction tangentielle (m)")
    ax.set_ylabel("Direction axiale (m)")
    ax.set_title("Projection 2D indicative des sections hub et tip")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()
 
 