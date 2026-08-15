"""Round-trip tests for the io writers/readers."""

import numpy as np

from liulu.io.readers import read_xi_table, read_moments_table
from liulu.io.writers import write_xi_2d, write_multipoles


def test_multipoles_write_read_roundtrip(tmp_path):
    s = np.geomspace(1.0, 50.0, 12)
    mp = {0: 20.0 * s ** -1.8, 2: -3.0 * s ** -1.5, 4: 0.2 * s ** -1.2}
    path = tmp_path / "multipoles.txt"
    write_multipoles(path, s, mp, header="test")
    data = np.loadtxt(path)
    np.testing.assert_allclose(data[:, 0], s, rtol=1e-7)
    for i, ell in enumerate((0, 2, 4)):
        np.testing.assert_allclose(data[:, 1 + i], mp[ell], rtol=1e-7)


def test_xi_2d_write_parse(tmp_path):
    s_perp = np.array([1.0, 2.0, 4.0])
    s_par = np.array([0.5, 1.5])
    xi = np.arange(6, dtype=np.float64).reshape(3, 2)
    path = tmp_path / "xi2d.txt"
    write_xi_2d(path, s_perp, s_par, xi, header="test")
    data = np.loadtxt(path)
    assert data.shape == (6, 3)
    np.testing.assert_allclose(data[:, 2].reshape(3, 2), xi, rtol=1e-7)
    np.testing.assert_allclose(sorted(set(data[:, 0])), s_perp)


def test_xi_and_moments_readers(tmp_path):
    r = np.geomspace(1.0, 30.0, 8)
    xi = 5.0 * r ** -1.7
    p = tmp_path / "xi.txt"
    np.savetxt(p, np.column_stack([r, xi]))
    r2, xi2 = read_xi_table(p)
    np.testing.assert_allclose(r2, r)
    np.testing.assert_allclose(xi2, xi)

    m = np.column_stack([r, -100 * np.ones_like(r), 300 * np.ones_like(r),
                         250 * np.ones_like(r), -0.4 * np.ones_like(r)])
    pm = tmp_path / "mom.txt"
    np.savetxt(pm, m)
    out = read_moments_table(pm, gr_col=4)
    np.testing.assert_allclose(out["r"], r)
    np.testing.assert_allclose(out["sigma_t"], 250.0)
    np.testing.assert_allclose(out["gamma_r"], -0.4)
