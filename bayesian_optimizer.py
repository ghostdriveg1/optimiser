"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  AZeotropy 2026 Optimiser — Bayesian Optimization Engine (Agent Alpha)     ║
║  Architecture: GP Regression (Matérn 5/2 + WhiteKernel) + LCB Infill      ║
║  Budget: Strict 10 Queries (6 Anchor + 3 Active Learning + 1 Incumbent)   ║
╚══════════════════════════════════════════════════════════════════════════════╝

Usage:
    Competition mode (interactive):  python bayesian_optimizer.py
    Mock testing mode (automated):   python bayesian_optimizer.py --mock
"""

import sys
import argparse
import numpy as np
import warnings
from typing import List, Tuple, Optional

# scikit-optimize imports
from skopt import Optimizer
from skopt.space import Real
from skopt.sampler import Lhs
from skopt.learning import GaussianProcessRegressor
from skopt.learning.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel

# Visualization
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════
SEED = 42
np.random.seed(SEED)

C_BOUNDS = (275.0, 331.0)
R_BOUNDS = (59.0, 76.0)
MAX_QUERIES = 10
KAPPA_SCHEDULE = [1.96, 1.5, 1.0]  # Decaying exploration -> exploitation

DOMAIN_SPACE = [
    Real(C_BOUNDS[0], C_BOUNDS[1], name='Cost_C'),
    Real(R_BOUNDS[0], R_BOUNDS[1], name='Risk_R')
]

CORNER_POINTS = [
    [C_BOUNDS[0], R_BOUNDS[0]],   # (275, 59) -- bottom-left
    [C_BOUNDS[0], R_BOUNDS[1]],   # (275, 76) -- top-left
    [C_BOUNDS[1], R_BOUNDS[0]],   # (331, 59) -- bottom-right
    [C_BOUNDS[1], R_BOUNDS[1]],   # (331, 76) -- top-right
]


# ═══════════════════════════════════════════════════════════════════════════
# MOCK SIMULATOR (for --mock mode only)
# ═══════════════════════════════════════════════════════════════════════════
def mock_simulator(x: list) -> float:
    """
    Modified Branin-Hoo function scaled to C in [275,331], R in [59,76].
    Adds Gaussian noise N(0, 0.5) to simulate real-world uncertainty.
    """
    C, R = x[0], x[1]
    # Normalize to standard Branin domain
    c_norm = -5.0 + (C - C_BOUNDS[0]) / (C_BOUNDS[1] - C_BOUNDS[0]) * 15.0
    r_norm = 0.0 + (R - R_BOUNDS[0]) / (R_BOUNDS[1] - R_BOUNDS[0]) * 15.0

    a, b, c_coef = 1.0, 5.1 / (4 * np.pi**2), 5.0 / np.pi
    r_val, s, t = 6.0, 10.0, 1.0 / (8 * np.pi)

    term1 = a * (r_norm - b * c_norm**2 + c_coef * c_norm - r_val)**2
    term2 = s * (1 - t) * np.cos(c_norm)
    true_val = term1 + term2 + s
    noise = np.random.normal(0, 0.5)
    return true_val + noise


# ═══════════════════════════════════════════════════════════════════════════
# CORE ENGINE
# ═══════════════════════════════════════════════════════════════════════════

def build_gp_estimator() -> GaussianProcessRegressor:
    """Constructs the GP with Matern 5/2 + WhiteKernel for noise modeling."""
    kernel = (
        ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3))
        * Matern(length_scale=[1.0, 1.0], length_scale_bounds=(1e-2, 1e2), nu=2.5)
        + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e1))
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=20,
        random_state=SEED
    )


def generate_initial_points() -> List[list]:
    """Phase 1: 4 corners + 2 Maximin LHS interior points = 6 runs."""
    lhs_sampler = Lhs(criterion="maximin", iterations=10000)
    interior_pts = lhs_sampler.generate(DOMAIN_SPACE, n_samples=2, random_state=SEED)
    return CORNER_POINTS + interior_pts


def build_optimizer() -> Optimizer:
    """Creates the skopt Optimizer with our custom GP estimator."""
    return Optimizer(
        dimensions=DOMAIN_SPACE,
        base_estimator=build_gp_estimator(),
        n_initial_points=0,       # We handle initialization manually
        acq_func="LCB",
        acq_optimizer="lbfgs",
        random_state=SEED
    )


def get_T_from_user(run_number: int, C: float, R: float) -> float:
    """Interactive prompt: user enters the T value from the web simulator."""
    print(f"\n   +-- ACTION REQUIRED -------------------------------------+")
    print(f"   |  Enter C = {C:.2f}, R = {R:.2f} into the simulator.   |")
    print(f"   +-------------------------------------------------------+")
    while True:
        try:
            val = float(input(f"   >> Run {run_number} -- Paste the returned T value: "))
            return val
        except ValueError:
            print("   X Invalid input. Enter a numeric T value.")


def stagnation_check(new_point: list, existing_points: list, threshold: float = 0.1) -> bool:
    """Returns True if new_point is dangerously close to any existing point."""
    for pt in existing_points:
        c_diff = abs(new_point[0] - pt[0]) / (C_BOUNDS[1] - C_BOUNDS[0])
        r_diff = abs(new_point[1] - pt[1]) / (R_BOUNDS[1] - R_BOUNDS[0])
        if c_diff < threshold and r_diff < threshold:
            return True
    return False


def uncertainty_calibration_check(model, X_observed: list, Y_observed: list) -> dict:
    """After 8 runs: checks if 95% CIs encompass the observed values."""
    X_arr = np.array(X_observed)
    Y_arr = np.array(Y_observed)
    mu, sigma = model.predict(X_arr, return_std=True)

    within_ci = 0
    results = []
    for i in range(len(Y_arr)):
        lower = mu[i] - 1.96 * sigma[i]
        upper = mu[i] + 1.96 * sigma[i]
        covered = lower <= Y_arr[i] <= upper
        if covered:
            within_ci += 1
        results.append({
            'point': X_observed[i],
            'observed': Y_arr[i],
            'predicted': mu[i],
            'ci_lower': lower,
            'ci_upper': upper,
            'covered': covered
        })

    coverage = within_ci / len(Y_arr)
    return {'coverage': coverage, 'details': results, 'pass': coverage >= 0.70}


def find_incumbent(optimizer: Optimizer) -> Tuple[list, float]:
    """Evaluates a dense grid on the surrogate mean to find predicted global min."""
    model = optimizer.models[-1]
    # Use a fast uniform grid instead of expensive Maximin LHS
    C_grid = np.linspace(C_BOUNDS[0], C_BOUNDS[1], 200)
    R_grid = np.linspace(R_BOUNDS[0], R_BOUNDS[1], 200)
    CC, RR = np.meshgrid(C_grid, R_grid)
    test_points = np.column_stack([CC.ravel(), RR.ravel()])  # 40,000 points
    mean_preds, _ = model.predict(test_points, return_std=True)
    best_idx = np.argmin(mean_preds)
    return list(test_points[best_idx]), float(mean_preds[best_idx])


# ═══════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════

def generate_plots(optimizer: Optimizer, X_all: list, Y_all: list, output_dir: str = "."):
    """Generates 3D surface, 2D variance contour, and convergence plots."""
    model = optimizer.models[-1]

    # Create evaluation grid
    C_grid = np.linspace(C_BOUNDS[0], C_BOUNDS[1], 100)
    R_grid = np.linspace(R_BOUNDS[0], R_BOUNDS[1], 100)
    CC, RR = np.meshgrid(C_grid, R_grid)
    grid_points = np.column_stack([CC.ravel(), RR.ravel()])

    mu_grid, sigma_grid = model.predict(grid_points, return_std=True)
    MU = mu_grid.reshape(CC.shape)
    SIGMA = sigma_grid.reshape(CC.shape)

    X_arr = np.array(X_all)

    # ── Plot 1: 3D Surrogate Surface ──
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(CC, RR, MU, cmap='viridis', alpha=0.7, edgecolor='none')
    ax.scatter(X_arr[:, 0], X_arr[:, 1], Y_all, color='red', s=80, zorder=5,
               edgecolors='black', linewidths=1, label='Observed Points')
    ax.set_xlabel('Cost (C)', fontsize=12)
    ax.set_ylabel('Risk (R)', fontsize=12)
    ax.set_zlabel('Total Cost (T)', fontsize=12)
    ax.set_title('GP Surrogate Mean mu(C, R)', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/plot_3d_surrogate.png", dpi=150)
    plt.close()
    print(f"   [OK] Saved: {output_dir}/plot_3d_surrogate.png")

    # ── Plot 2: 2D Predictive Variance Contour ──
    fig, ax = plt.subplots(figsize=(10, 7))
    contour = ax.contourf(CC, RR, SIGMA**2, levels=30, cmap='inferno')
    plt.colorbar(contour, ax=ax, label='Predictive Variance sigma^2(C, R)')
    ax.scatter(X_arr[:6, 0], X_arr[:6, 1], color='cyan', s=100, edgecolors='white',
               linewidths=1.5, marker='s', zorder=5, label='Phase 1 (Anchor)')
    if len(X_arr) > 6:
        ax.scatter(X_arr[6:9, 0], X_arr[6:9, 1], color='lime', s=100, edgecolors='white',
                   linewidths=1.5, marker='^', zorder=5, label='Phase 2 (Active Learning)')
    if len(X_arr) > 9:
        ax.scatter(X_arr[9, 0], X_arr[9, 1], color='red', s=150, edgecolors='white',
                   linewidths=2, marker='*', zorder=5, label='Phase 3 (Incumbent)')
    ax.set_xlabel('Cost (C)', fontsize=12)
    ax.set_ylabel('Risk (R)', fontsize=12)
    ax.set_title('Predictive Variance Landscape sigma^2(C, R)', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/plot_variance_contour.png", dpi=150)
    plt.close()
    print(f"   [OK] Saved: {output_dir}/plot_variance_contour.png")

    # ── Plot 3: Convergence Plot ──
    fig, ax = plt.subplots(figsize=(10, 5))
    cumulative_best = [min(Y_all[:i+1]) for i in range(len(Y_all))]
    runs = list(range(1, len(Y_all) + 1))
    ax.plot(runs, Y_all, 'o--', color='steelblue', label='Observed T', markersize=8)
    ax.plot(runs, cumulative_best, 's-', color='crimson', label='Best T so far', markersize=8)
    ax.set_xlabel('Run Number', fontsize=12)
    ax.set_ylabel('Total Cost (T)', fontsize=12)
    ax.set_title('Convergence History', fontsize=14, fontweight='bold')
    ax.set_xticks(runs)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/plot_convergence.png", dpi=150)
    plt.close()
    print(f"   [OK] Saved: {output_dir}/plot_convergence.png")

    # ── Plot 4: 2D Surrogate Mean Contour ──
    fig, ax = plt.subplots(figsize=(10, 7))
    contour = ax.contourf(CC, RR, MU, levels=30, cmap='viridis')
    plt.colorbar(contour, ax=ax, label='Predicted Mean mu(C, R)')
    ax.scatter(X_arr[:, 0], X_arr[:, 1], color='red', s=80, edgecolors='white',
               linewidths=1.5, zorder=5, label='Queried Points')
    ax.set_xlabel('Cost (C)', fontsize=12)
    ax.set_ylabel('Risk (R)', fontsize=12)
    ax.set_title('GP Surrogate Mean Contour mu(C, R)', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/plot_mean_contour.png", dpi=150)
    plt.close()
    print(f"   [OK] Saved: {output_dir}/plot_mean_contour.png")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def run_pipeline(use_mock: bool = False, output_dir: str = "."):
    """
    Full 10-query Bayesian Optimization pipeline.
    
    Args:
        use_mock: If True, uses the Branin-Hoo mock simulator automatically.
                  If False, pauses for manual T value entry (competition mode).
        output_dir: Directory to save plots.
    """
    print("=" * 70)
    print("  AZeotropy 2026 -- BAYESIAN OPTIMIZATION ENGINE")
    print("  Kernel: Matern 5/2 + WhiteKernel | Acquisition: LCB (decaying kappa)")
    print("  Query Budget: 10 (6 Anchor + 3 Active + 1 Incumbent)")
    print("=" * 70)

    # -- PHASE 1: Anchor Points (Runs 1-6) --
    print("\n" + "-" * 70)
    print("  PHASE 1: INITIALIZATION -- 4 Corners + 2 LHS Interior")
    print("-" * 70)

    initial_X = generate_initial_points()
    initial_Y = []

    for i, pt in enumerate(initial_X):
        run_num = i + 1
        print(f"\n  Run {run_num}: C = {pt[0]:.2f}, R = {pt[1]:.2f}")
        if use_mock:
            T = mock_simulator(pt)
            print(f"   -> [MOCK] T = {T:.4f}")
        else:
            T = get_T_from_user(run_num, pt[0], pt[1])
        initial_Y.append(T)

    print(f"\n  [OK] Phase 1 complete. {len(initial_Y)} observations collected.")
    print(f"  Current best T = {min(initial_Y):.4f}")

    # Build optimizer and seed with initial data
    opt = build_optimizer()
    opt.tell(initial_X, initial_Y)

    all_X = list(initial_X)
    all_Y = list(initial_Y)

    # -- PHASE 2: Active Learning (Runs 7-9) --
    print("\n" + "-" * 70)
    print("  PHASE 2: ACTIVE LEARNING -- LCB Sequential Infill")
    print("-" * 70)

    for step in range(3):
        run_num = 7 + step
        kappa = KAPPA_SCHEDULE[step]
        print(f"\n  Run {run_num} | kappa = {kappa:.2f} ({'Explore' if kappa > 1.5 else 'Exploit'})")

        opt.acq_func_kwargs = {"kappa": kappa}
        next_x = opt.ask()

        # Stagnation check
        if stagnation_check(next_x, all_X):
            print(f"  WARNING: STAGNATION DETECTED -- point too close to existing query.")
            print(f"    Original suggestion: C = {next_x[0]:.2f}, R = {next_x[1]:.2f}")
            # Inject a Sobol-like random point
            next_x = [
                np.random.uniform(C_BOUNDS[0], C_BOUNDS[1]),
                np.random.uniform(R_BOUNDS[0], R_BOUNDS[1])
            ]
            print(f"    e-greedy override:   C = {next_x[0]:.2f}, R = {next_x[1]:.2f}")

        print(f"  -> Query: C = {next_x[0]:.2f}, R = {next_x[1]:.2f}")

        if use_mock:
            T = mock_simulator(next_x)
            print(f"   -> [MOCK] T = {T:.4f}")
        else:
            T = get_T_from_user(run_num, next_x[0], next_x[1])

        opt.tell(next_x, T)
        all_X.append(next_x)
        all_Y.append(T)

        print(f"  Current best T = {min(all_Y):.4f}")

        # Uncertainty calibration after run 8
        if run_num == 8:
            print("\n  -- DIAGNOSTIC: Uncertainty Calibration Check --")
            cal = uncertainty_calibration_check(opt.models[-1], all_X, all_Y)
            status = "PASS" if cal['pass'] else "FAIL (consider widening WhiteKernel bounds)"
            print(f"  95% CI coverage: {cal['coverage']*100:.0f}% -- {status}")

    # -- PHASE 3: Incumbent Replication (Run 10) --
    print("\n" + "-" * 70)
    print("  PHASE 3: INCUMBENT EXTRACTION -- Surrogate Mean Minimization")
    print("-" * 70)

    best_x, best_mu = find_incumbent(opt)
    print(f"\n  Predicted global minimum (from 50k-point surrogate scan):")
    print(f"  C* = {best_x[0]:.2f}, R* = {best_x[1]:.2f}")
    print(f"  Predicted mu(C*, R*) = {best_mu:.4f}")
    print(f"\n  +=====================================================+")
    print(f"  |  FINAL RUN 10: Submit C = {best_x[0]:.2f}, R = {best_x[1]:.2f}  |")
    print(f"  +=====================================================+")

    if use_mock:
        T_final = mock_simulator(best_x)
        print(f"  -> [MOCK] Final T* = {T_final:.4f}")
    else:
        T_final = get_T_from_user(10, best_x[0], best_x[1])

    all_X.append(best_x)
    all_Y.append(T_final)

    # ── FINAL SUMMARY ──
    print("\n" + "=" * 70)
    print("  MISSION COMPLETE -- 10/10 QUERIES EXECUTED")
    print("=" * 70)

    best_observed_idx = np.argmin(all_Y)
    print(f"\n  Best Observed Point:")
    print(f"    C = {all_X[best_observed_idx][0]:.2f}")
    print(f"    R = {all_X[best_observed_idx][1]:.2f}")
    print(f"    T = {all_Y[best_observed_idx]:.4f}")
    print(f"\n  Surrogate-Predicted Minimum:")
    print(f"    C* = {best_x[0]:.2f}, R* = {best_x[1]:.2f}, mu* = {best_mu:.4f}")

    # Data table for the report
    print("\n  +-----+----------+----------+-----------+")
    print("  | Run |   C      |   R      |     T     |")
    print("  +-----+----------+----------+-----------+")
    for i in range(len(all_X)):
        print(f"  | {i+1:>3} | {all_X[i][0]:>8.2f} | {all_X[i][1]:>8.2f} | {all_Y[i]:>9.4f} |")
    print("  +-----+----------+----------+-----------+")

    # Generate plots
    print("\n  Generating diagnostic plots...")
    try:
        generate_plots(opt, all_X, all_Y, output_dir)
    except Exception as e:
        print(f"  WARNING: Plot generation failed: {e}")

    return {
        'all_X': all_X,
        'all_Y': all_Y,
        'best_x': best_x,
        'best_mu': best_mu,
        'best_observed_T': all_Y[best_observed_idx],
        'optimizer': opt,
        'total_queries': len(all_X)
    }


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AZeotropy 2026 Bayesian Optimization Engine"
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Run with the mock Branin-Hoo simulator (no manual input needed)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=".",
        help="Directory to save diagnostic plots"
    )
    args = parser.parse_args()

    results = run_pipeline(use_mock=args.mock, output_dir=args.output_dir)
