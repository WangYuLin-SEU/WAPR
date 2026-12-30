import numpy as np
import pytest

from wapr.mesh_extent import mesh_extent_m


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_mesh_extent_rejects_non_finite_vertices(bad):
    vertices = np.array([[0.0, 0.0, 0.0], [bad, 1.0, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        mesh_extent_m(vertices)


def test_mesh_extent_still_measures_finite_vertices():
    vertices = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
    assert mesh_extent_m(vertices) == pytest.approx(5.0)
