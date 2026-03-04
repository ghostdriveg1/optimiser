"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  AZeotropy 2026 — Mock Simulator (Agent Beta)                              ║
║  Modified Branin-Hoo function scaled to C∈[275,331], R∈[59,76]            ║
║  Gaussian noise N(0, 0.5) injected for realistic uncertainty modeling       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════
C_MIN, C_MAX = 275.0, 331.0
R_MIN, R_MAX = 59.0, 76.0
NOISE_STD = 0.5


# ═══════════════════════════════════════════════════════════════════════════
# BRANIN-HOO BASE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════
# Standard Branin-Hoo has 3 global minima at:
#   x1 = -π, x2 ≈ 12.275  →  f = 0.397887
#   x1 = π,  x2 ≈ 2.275   →  f = 0.397887
#   x1 = 9.42478, x2 ≈ 2.475 → f = 0.397887
#
# We scale from C∈[275,331] → x1∈[-5,10] and R∈[59,76] → x2∈[0,15]


def _normalize(C: float, R: float):
    """Maps from competition domain to standard Branin domain."""
    x1 = -5.0 + (C - C_MIN) / (C_MAX - C_MIN) * 15.0   # [-5, 10]
    x2 = 0.0 + (R - R_MIN) / (R_MAX - R_MIN) * 15.0     # [0, 15]
    return x1, x2


def _inverse_normalize(x1: float, x2: float):
    """Maps from Branin domain back to competition domain."""
    C = C_MIN + (x1 + 5.0) / 15.0 * (C_MAX - C_MIN)
    R = R_MIN + x2 / 15.0 * (R_MAX - R_MIN)
    return C, R


def true_T(C: float, R: float) -> float:
    """
    Noise-free ground truth of the modified Branin-Hoo function.
    Use this ONLY for validation — never in the optimization loop.
    """
    x1, x2 = _normalize(C, R)

    a = 1.0
    b = 5.1 / (4.0 * np.pi**2)
    c = 5.0 / np.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * np.pi)

    term1 = a * (x2 - b * x1**2 + c * x1 - r)**2
    term2 = s * (1.0 - t) * np.cos(x1)
    return term1 + term2 + s


def mock_T(C: float, R: float, noise_std: float = NOISE_STD) -> float:
    """
    Noisy evaluation of the black-box function.
    This is what the competition simulator would return.
    
    Args:
        C: Cost value in [275, 331]
        R: Risk value in [59, 76]
        noise_std: Standard deviation of Gaussian noise (default 0.5)
    
    Returns:
        T value with additive Gaussian noise
    """
    return true_T(C, R) + np.random.normal(0, noise_std)


def mock_simulator_interface(x: list) -> float:
    """List-interface wrapper for compatibility with bayesian_optimizer.py."""
    return mock_T(x[0], x[1])


# ═══════════════════════════════════════════════════════════════════════════
# KNOWN GLOBAL MINIMA (for validation)
# ═══════════════════════════════════════════════════════════════════════════

def get_known_minima():
    """
    Returns the known global minima of the Branin-Hoo function,
    mapped back to competition coordinates.
    
    The standard Branin has 3 global minima, but only some may fall
    within our bounded domain C∈[275,331], R∈[59,76].
    """
    # Standard Branin minima in (x1, x2) space
    branin_minima = [
        (-np.pi, 12.275),
        (np.pi, 2.275),
        (9.42478, 2.475),
    ]

    valid_minima = []
    for x1, x2 in branin_minima:
        C, R = _inverse_normalize(x1, x2)
        if C_MIN <= C <= C_MAX and R_MIN <= R <= R_MAX:
            T = true_T(C, R)
            valid_minima.append({'C': C, 'R': R, 'T': T, 'x1': x1, 'x2': x2})

    return valid_minima


def get_global_minimum_on_grid(grid_resolution: int = 1000) -> dict:
    """
    Brute-force search for the true global minimum within our bounded domain.
    Used as ground truth for testing convergence.
    """
    C_vals = np.linspace(C_MIN, C_MAX, grid_resolution)
    R_vals = np.linspace(R_MIN, R_MAX, grid_resolution)

    best_T = np.inf
    best_C, best_R = None, None

    for C in C_vals:
        for R in R_vals:
            T = true_T(C, R)
            if T < best_T:
                best_T = T
                best_C = C
                best_R = R

    return {'C': best_C, 'R': best_R, 'T': best_T}


# ═══════════════════════════════════════════════════════════════════════════
# STANDALONE DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Mock Simulator Diagnostics")
    print("=" * 60)

    # Show known Branin minima in our domain
    print("\n  Known Branin-Hoo minima within domain:")
    minima = get_known_minima()
    if not minima:
        print("  (None of the 3 standard minima fall within bounds)")
    for m in minima:
        print(f"    C = {m['C']:.2f}, R = {m['R']:.2f}, T = {m['T']:.4f}")

    # Brute-force grid search
    print("\n  Brute-force grid search (1000×1000)...")
    gmin = get_global_minimum_on_grid()
    print(f"    Global min: C = {gmin['C']:.2f}, R = {gmin['R']:.2f}, T = {gmin['T']:.4f}")

    # Test corners
    print("\n  Corner evaluations (noise-free):")
    corners = [
        (C_MIN, R_MIN), (C_MIN, R_MAX),
        (C_MAX, R_MIN), (C_MAX, R_MAX)
    ]
    for c, r in corners:
        print(f"    T({c:.0f}, {r:.0f}) = {true_T(c, r):.4f}")

    # Show noise effect
    print("\n  Noise stability test (10 evals at global min):")
    for i in range(10):
        noisy = mock_T(gmin['C'], gmin['R'])
        print(f"    Trial {i+1}: T = {noisy:.4f}")
