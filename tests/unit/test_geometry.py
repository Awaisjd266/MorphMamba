import numpy as np
import pytest

from morphmamba.morphology.targets import morphology_targets


@pytest.mark.parametrize("kind", ["empty", "point", "horizontal", "vertical", "diagonal", "T", "Y", "X", "loop", "arc"])
def test_geometric_fixtures(kind):
    y = np.zeros((41, 41), bool)
    yy, xx = np.indices(y.shape)
    if kind == "point":
        y[20, 20] = True
    elif kind == "horizontal":
        y[20, 4:37] = True
    elif kind == "vertical":
        y[4:37, 20] = True
    elif kind == "diagonal":
        y[np.arange(4, 37), np.arange(4, 37)] = True
    elif kind == "T":
        y[10, 5:36] = True
        y[10:37, 20] = True
    elif kind == "Y":
        y[20:37, 20] = True
        for i in range(15):
            y[20 - i, 20 - i] = y[20 - i, 20 + i] = True
    elif kind == "X":
        y[np.arange(4, 37), np.arange(4, 37)] = True
        y[np.arange(4, 37), np.arange(36, 3, -1)] = True
    elif kind == "loop":
        y = np.abs(np.sqrt((yy - 20) ** 2 + (xx - 20) ** 2) - 12) < 0.7
    elif kind == "arc":
        y = np.abs(yy - (12 + 0.025 * (xx - 20) ** 2)) < 0.6
    output = morphology_targets(y)
    g, valid = output["geometry"], output["valid"]
    assert np.isfinite(g).all()
    assert ((g[[0, 3, 4, 5, 6]] >= 0) & (g[[0, 3, 4, 5, 6]] <= 1)).all()
    assert np.abs(g[1:3]).max() <= 1 + 1e-6
    assert np.allclose(np.linalg.norm(g[1:3, valid[0] > 0], axis=0), 1, atol=1e-6)
    if kind in ("empty", "point"):
        assert valid[0].sum() == 0
    if kind == "horizontal":
        np.testing.assert_allclose(g[1:3, 20, 20], [1, 0], atol=1e-6)
        assert g[3, 20, 20] < 1e-6
        assert g[4, 20, 20] * 32 == 2
    if kind == "vertical":
        np.testing.assert_allclose(g[1:3, 20, 20], [-1, 0], atol=1e-6)
    if kind in ("T", "Y", "X"):
        assert g[5].sum() > 0
        assert valid[0, g[5] > 0].sum() == 0
