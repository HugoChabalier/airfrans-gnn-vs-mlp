"""Checks of the force integration and graph construction on shapes with known answers.

They need no dataset: an ellipse stands in for the airfoil.  Run with:  python -m pytest
"""
import numpy as np
import pytest
import torch

from common import (NU, dim_targets, force_coefficients, knn_edges, nondim_targets, subsample,
                    surface_order)

U = 30.0
Q = 0.5 * U**2
A, B = 0.5, 0.1  # ellipse semi-axes (chord 1)
WALL_DIST = 1e-5


def ellipse(n=2000, flip_normals=False):
    """Surface nodes followed by one off-wall node above each; zero angle of attack."""
    t = 2 * np.pi * (np.arange(n) + 0.5) / n
    surface = np.stack([0.5 + A * np.cos(t), B * np.sin(t)], axis=1)
    normal = np.stack([np.cos(t) / A, np.sin(t) / B], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)

    pos = np.concatenate([surface, surface + WALL_DIST * normal])
    x = np.zeros((2 * n, 5))
    x[:, 0] = U
    x[n:, 2] = WALL_DIST
    x[:n, 3:5] = -normal if flip_normals else normal
    surf = np.arange(2 * n) < n
    wall_nb = np.arange(n) + n
    return pos, x, np.zeros((2 * n, 4)), surf, wall_nb


def test_uniform_pressure_gives_no_force():
    pos, x, y, surf, wall_nb = ellipse()
    y[:, 2] = 100.0
    c = force_coefficients(pos, x, y, surf, wall_nb)
    assert c["cd"] == pytest.approx(0, abs=1e-6)
    assert c["cl"] == pytest.approx(0, abs=1e-6)


def test_linear_pressure_gives_buoyancy():
    """p = -G y pushes the body up with force G * area (divergence theorem)."""
    pos, x, y, surf, wall_nb = ellipse()
    G = 50.0
    y[:, 2] = -G * pos[:, 1]
    c = force_coefficients(pos, x, y, surf, wall_nb)
    assert c["cl"] == pytest.approx(G * np.pi * A * B / Q, rel=1e-3)
    assert c["cd"] == pytest.approx(0, abs=1e-6)


def test_wall_shear_gives_viscous_drag_only():
    pos, x, y, surf, wall_nb = ellipse()
    n = len(wall_nb)
    u0 = 0.2
    y[n:, 0] = u0
    c = force_coefficients(pos, x, y, surf, wall_nb)
    # Integral of tau_x over the ellipse: tau_x = NU u0 (1 - n_x^2) / d
    fine = np.linspace(0, 2 * np.pi, 200_001)
    speed = np.hypot(A * np.sin(fine), B * np.cos(fine))
    n_x = B * np.cos(fine) / speed
    integrand = (1 - n_x**2) * speed
    integral = ((integrand[1:] + integrand[:-1]) / 2 * np.diff(fine)).sum()
    assert c["cd_v"] == pytest.approx(NU * u0 / WALL_DIST * integral / Q, rel=1e-3)
    assert c["cd_p"] == 0


def test_result_does_not_depend_on_normal_orientation():
    results = []
    for flip in (False, True):
        pos, x, y, surf, wall_nb = ellipse(flip_normals=flip)
        y[:, 2] = -50.0 * pos[:, 1] + 20.0 * pos[:, 0]
        results.append(force_coefficients(pos, x, y, surf, wall_nb))
    assert results[0]["cd"] == pytest.approx(results[1]["cd"])
    assert results[0]["cl"] == pytest.approx(results[1]["cl"])


def test_surface_order_is_a_closed_loop():
    pos, x, _, surf, _ = ellipse()
    shuffled = np.random.default_rng(0).permutation(surf.sum())
    p, n = pos[surf][shuffled], x[surf, 3:5][shuffled]
    loop = p[surface_order(p, n)]
    steps = np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1)
    assert steps.max() < 2 * np.pi * A / len(loop) * 1.01


def test_subsample_keeps_what_the_forces_need():
    pos, x, y, surf, wall_nb = ellipse(n=300)
    rng = np.random.default_rng(0)
    pos = np.concatenate([pos, rng.uniform(-2, 3, (5000, 2))])
    x = np.concatenate([x, np.tile([U, 0, 1, 0, 0], (5000, 1))])
    y = np.concatenate([y, np.zeros((5000, 4))])
    y[:, 2] = -50.0 * pos[:, 1]
    surf = np.concatenate([surf, np.zeros(5000, dtype=bool)])
    full = {"pos": pos, "x": x, "y": y, "surf": surf, "wall_nb": wall_nb}

    small = subsample(full, 1000, rng)
    assert len(small["pos"]) == 1000
    assert small["surf"].sum() == surf.sum()
    assert force_coefficients(**small)["cl"] == pytest.approx(force_coefficients(**full)["cl"])


def test_nondimensional_targets_round_trip():
    rng = np.random.default_rng(0)
    x = np.tile([U, 3.0, 0.1, 0, 0], (50, 1))
    y = rng.normal(size=(50, 4))
    np.testing.assert_allclose(dim_targets(x, nondim_targets(x, y)), y)


def test_knn_edges():
    pos = np.random.default_rng(0).uniform(size=(200, 2))
    edges = knn_edges(pos, k=5)
    assert edges.shape == (2, 1000)
    assert (edges[0] != edges[1]).all()
    assert (torch.bincount(edges[1]) == 5).all()
