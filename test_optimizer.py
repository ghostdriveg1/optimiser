"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  AZeotropy 2026 — Automated Test Suite (Agent Beta)                        ║
║  Validates the full 10-query BO pipeline against the mock simulator        ║
╚══════════════════════════════════════════════════════════════════════════════╝

Run:  python test_optimizer.py
"""

import sys
import numpy as np
from io import StringIO

# Import our modules
from mock_simulator import true_T, get_global_minimum_on_grid
from bayesian_optimizer import (
    run_pipeline, generate_initial_points, build_optimizer,
    mock_simulator, stagnation_check, uncertainty_calibration_check,
    C_BOUNDS, R_BOUNDS, SEED
)


def separator(title: str):
    print(f"\n{'═' * 60}")
    print(f"  TEST: {title}")
    print(f"{'═' * 60}")


def test_query_count():
    """Test 1: Exactly 10 queries must be executed."""
    separator("Query Count = 10")

    np.random.seed(SEED)
    results = run_pipeline(use_mock=True, output_dir=".")

    n = results['total_queries']
    if n == 10:
        print(f"  ✓ PASS — Total queries: {n}")
        return True
    else:
        print(f"  ✗ FAIL — Expected 10, got {n}")
        return False


def test_convergence_accuracy(tolerance_pct: float = 5.0):
    """Test 2: Predicted optimum within tolerance% of true global min."""
    separator(f"Convergence Accuracy (≤{tolerance_pct}% error)")

    # Find true global minimum via brute-force
    print("  Computing true global minimum (brute-force grid)...")
    gmin = get_global_minimum_on_grid(grid_resolution=500)
    print(f"  True minimum: C = {gmin['C']:.2f}, R = {gmin['R']:.2f}, T = {gmin['T']:.4f}")

    # Run the optimizer
    np.random.seed(SEED)
    results = run_pipeline(use_mock=True, output_dir=".")

    predicted_T = true_T(results['best_x'][0], results['best_x'][1])
    error_pct = abs(predicted_T - gmin['T']) / abs(gmin['T']) * 100.0

    print(f"\n  Predicted optimal: C = {results['best_x'][0]:.2f}, R = {results['best_x'][1]:.2f}")
    print(f"  Predicted T (noise-free): {predicted_T:.4f}")
    print(f"  True minimum T: {gmin['T']:.4f}")
    print(f"  Error: {error_pct:.2f}%")

    if error_pct <= tolerance_pct:
        print(f"  ✓ PASS — Within {tolerance_pct}% tolerance")
        return True
    else:
        print(f"  ✗ FAIL — Error {error_pct:.2f}% exceeds {tolerance_pct}% tolerance")
        return False


def test_no_stagnation():
    """Test 3: No two query points are dangerously close."""
    separator("No Stagnation (all points well-separated)")

    np.random.seed(SEED)
    results = run_pipeline(use_mock=True, output_dir=".")
    X = results['all_X']

    stagnation_found = False
    for i in range(1, len(X)):
        for j in range(i):
            c_diff = abs(X[i][0] - X[j][0]) / (C_BOUNDS[1] - C_BOUNDS[0])
            r_diff = abs(X[i][1] - X[j][1]) / (R_BOUNDS[1] - R_BOUNDS[0])
            if c_diff < 0.02 and r_diff < 0.02:
                print(f"  ⚠ Points {j+1} and {i+1} are very close:")
                print(f"    ({X[j][0]:.2f}, {X[j][1]:.2f}) ↔ ({X[i][0]:.2f}, {X[i][1]:.2f})")
                stagnation_found = True

    if not stagnation_found:
        print("  ✓ PASS — All query points are well-separated")
        return True
    else:
        print("  ✗ FAIL — Stagnation detected between some points")
        return False


def test_domain_compliance():
    """Test 4: All queried points lie within the domain bounds."""
    separator("Domain Compliance")

    np.random.seed(SEED)
    results = run_pipeline(use_mock=True, output_dir=".")

    violations = 0
    for i, x in enumerate(results['all_X']):
        c_ok = C_BOUNDS[0] <= x[0] <= C_BOUNDS[1]
        r_ok = R_BOUNDS[0] <= x[1] <= R_BOUNDS[1]
        if not (c_ok and r_ok):
            print(f"  ✗ Run {i+1}: ({x[0]:.2f}, {x[1]:.2f}) OUT OF BOUNDS")
            violations += 1

    if violations == 0:
        print(f"  ✓ PASS — All {len(results['all_X'])} points within domain")
        return True
    else:
        print(f"  ✗ FAIL — {violations} out-of-bounds points")
        return False


def test_gp_calibration():
    """Test 5: GP 95% confidence intervals cover ≥70% of observed points."""
    separator("GP Uncertainty Calibration")

    np.random.seed(SEED)
    results = run_pipeline(use_mock=True, output_dir=".")

    model = results['optimizer'].models[-1]
    cal = uncertainty_calibration_check(model, results['all_X'], results['all_Y'])

    print(f"  Coverage: {cal['coverage']*100:.0f}%")
    for d in cal['details']:
        status = "✓" if d['covered'] else "✗"
        print(f"    {status} ({d['point'][0]:.1f}, {d['point'][1]:.1f}): "
              f"obs={d['observed']:.2f}, pred={d['predicted']:.2f}, "
              f"CI=[{d['ci_lower']:.2f}, {d['ci_upper']:.2f}]")

    if cal['pass']:
        print(f"  ✓ PASS — {cal['coverage']*100:.0f}% coverage ≥ 70% threshold")
        return True
    else:
        print(f"  ✗ FAIL — {cal['coverage']*100:.0f}% coverage < 70% threshold")
        return False


def test_initial_points_structure():
    """Test 6: Phase 1 correctly has 4 corners + 2 interior."""
    separator("Initial Points Structure (4 corners + 2 interior)")

    pts = generate_initial_points()
    assert len(pts) == 6, f"Expected 6 initial points, got {len(pts)}"

    # Check corners
    expected_corners = [
        [275.0, 59.0], [275.0, 76.0],
        [331.0, 59.0], [331.0, 76.0]
    ]
    for i, (expected, actual) in enumerate(zip(expected_corners, pts[:4])):
        assert expected == actual, f"Corner {i+1} mismatch: {expected} != {actual}"

    # Check interior points are strictly inside the domain
    for i, pt in enumerate(pts[4:]):
        assert C_BOUNDS[0] < pt[0] < C_BOUNDS[1], f"Interior point {i+1} C out of interior"
        assert R_BOUNDS[0] < pt[1] < R_BOUNDS[1], f"Interior point {i+1} R out of interior"

    print("  ✓ PASS — 4 corners verified, 2 interior points within bounds")
    return True


# ═══════════════════════════════════════════════════════════════════════════
# TEST RUNNER
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("╔" + "═" * 58 + "╗")
    print("║  AZeotropy 2026 — AUTOMATED TEST SUITE                  ║")
    print("║  Testing full BO pipeline against mock Branin-Hoo        ║")
    print("╚" + "═" * 58 + "╝")

    tests = [
        ("Initial Points Structure", test_initial_points_structure),
        ("Query Count", test_query_count),
        ("Domain Compliance", test_domain_compliance),
        ("Convergence Accuracy", test_convergence_accuracy),
        ("No Stagnation", test_no_stagnation),
        ("GP Calibration", test_gp_calibration),
    ]

    results = {}
    for name, fn in tests:
        try:
            results[name] = fn()
        except Exception as e:
            print(f"  ✗ EXCEPTION: {e}")
            results[name] = False

    # ── Final Summary ──
    print("\n" + "=" * 60)
    print("  FINAL TEST RESULTS")
    print("=" * 60)

    passed = 0
    for name, result in results.items():
        icon = "✓" if result else "✗"
        print(f"  {icon}  {name}")
        if result:
            passed += 1

    total = len(results)
    print(f"\n  Score: {passed}/{total} tests passed")

    if passed == total:
        print("\n  ╔═══════════════════════════════════════╗")
        print("  ║  ALL TESTS PASSED — SYSTEM IS GO  🚀  ║")
        print("  ╚═══════════════════════════════════════╝")
        return 0
    else:
        print(f"\n  ⚠  {total - passed} test(s) failed. Review output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
