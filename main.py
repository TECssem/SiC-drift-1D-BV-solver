import math
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np


def drift_region_thickness_SiC(Nd_cm3, V_block, E_crit=2.8e6):
    """
    Compute the minimum drift region thickness in 4H-SiC
    for a trapezoidal electric field profile.

    Parameters
    ----------
    Nd_cm3 : float
        Background doping concentration in cm^-3 (n-type)
    V_block : float
        Required blocking voltage in Volts
    E_crit : float
        Critical electric field in V/cm (default ~2.8e6 V/cm for 4H-SiC)

    Returns
    -------
    W_cm : float or None
        Required drift region thickness in cm, or None if no solution
        (requested V_block cannot be supported at that Nd and E_crit)
    """
    # Constants
    q = 1.602e-19         # Coulomb
    eps0 = 8.854e-14      # F/cm (vacuum permittivity)
    eps_sic = 9.7 * eps0  # permittivity of 4H-SiC

    # Field slope due to background doping
    slope = q * Nd_cm3 / eps_sic  # dE/dx (V/cm^2)

    # Voltage supported: V_block = E_crit*W - 0.5*slope*W^2
    # Quadratic: -0.5*slope*W^2 + E_crit*W - V_block = 0
    a = -0.5 * slope
    b = E_crit
    c = -V_block

    disc = b**2 - 4*a*c
    if disc < 0:
        return None

    W1 = (-b + math.sqrt(disc)) / (2*a)
    W2 = (-b - math.sqrt(disc)) / (2*a)

    W_candidates = [W for W in (W1, W2) if W > 0]
    if not W_candidates:
        return None

    return min(W_candidates)  # minimal thickness that supports V_block


def plot_field_SiC(Nd, Vb, E_crit=2.8e6, ax=None):
    """
    Plot the electric field profile in the 4H-SiC drift region
    for given Nd, Vb and E_crit (trapezoidal approximation).
    """
    W_cm = drift_region_thickness_SiC(Nd, Vb, E_crit)
    ax.cla()

    if W_cm is None:
        ax.text(0.5, 0.5, "No solution", ha="center", va="center")
        ax.set_axis_off()
        return

    # Recompute slope with 4H-SiC permittivity
    q = 1.602e-19
    eps0 = 8.854e-14
    eps_sic = 9.7 * eps0
    slope = q * Nd / eps_sic

    # E(x) = E_crit - slope * x
    x_um = np.linspace(0, W_cm * 1e4, 200)  # µm
    x_cm = x_um * 1e-4
    y = E_crit - slope * x_cm
    y[y < 0] = 0

    ax.plot(x_um, y, label="Electric field profile (4H-SiC)")
    ax.fill_between(x_um, y, alpha=0.2)
    ax.set_xlabel("Depth (µm)")
    ax.set_ylabel("Electric Field (V/cm)")
    ax.set_title(
        f"4H-SiC: V_block={Vb:.0f} V, Nd={Nd:.1e} cm⁻³\n"
        f"Thickness={W_cm*1e4:.1f} µm"
    )
    ax.legend()
    ax.grid(True)


if __name__ == "__main__":
    # Typical SiC drift region ballpark:
    # Nd0 = 1e16   # cm^-3
    Nd0 = 7e15  # cm^-3
    Vb0 = 3000   # V
    # Nd0 = 3e14  # cm^-3
    # Vb0 = 50000   # V

    fig, ax = plt.subplots()
    plt.subplots_adjust(left=0.25, bottom=0.35)

    plot_field_SiC(Nd0, Vb0, ax=ax)

    axcolor = 'lightgoldenrodyellow'
    axVb = plt.axes([0.25, 0.2, 0.65, 0.03], facecolor=axcolor)
    axNd = plt.axes([0.25, 0.1, 0.65, 0.03], facecolor=axcolor)

    # Allow up to 10 kV, because SiC can.
    sVb = Slider(axVb, 'V_block (V)', 200, 10000, valinit=Vb0, valstep=100)

    # Logarithmic doping slider (log10 scale): 1e14–1e17
    sNd = Slider(axNd, 'log10(Nd)', 14, 17, valinit=np.log10(Nd0), valstep=0.01)

    def update(val):
        Nd = 10**sNd.val
        Vb = sVb.val
        plot_field_SiC(Nd, Vb, ax=ax)
        fig.canvas.draw_idle()

    sVb.on_changed(update)
    sNd.on_changed(update)

    plt.show()