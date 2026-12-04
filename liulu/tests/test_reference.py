"""Stored-reference regression: the full pipeline (tabulated inputs ->
projection -> PDF -> streaming integral -> multipoles) must keep
reproducing the committed reference values.

If a change *intentionally* moves these numbers, regenerate with
``python liulu/tests/data/make_reference.py`` and say so in the commit.
"""

import os
import warnings

import numpy as np
import pytest

from liulu.tests.data.make_reference import reference_setup

_REF_PATH = os.path.join(os.path.dirname(__file__), "data",
                         "reference_multipoles.npz")


@pytest.mark.parametrize("name", ["gauss", "skewt", "norminvgauss"])
def test_multipoles_match_stored_reference(name):
    ref = np.load(_REF_PATH)
    s, models = reference_setup()
    np.testing.assert_allclose(s, ref["s"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp = models[name].multipoles(s, ell_max=4)
    for ell in (0, 2, 4):
        np.testing.assert_allclose(
            mp[ell], ref[f"{name}_xi{ell}"], rtol=5e-7,
            err_msg=f"{name} xi_{ell} drifted from the stored reference")
