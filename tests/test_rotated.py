from types import SimpleNamespace

import numpy as np
import pytest

from devito import Eq, Function, Grid, Operator
from examples.seismic.tti.operators import Gh_centered, Gzz_centered, Gzz_centered_2d


@pytest.mark.parametrize('dim', [2, 3])
def test_rotated_plane_wave(dim):
    """Check both projections against the Hessian of a tilted plane wave."""
    n = 49
    grid = Grid(shape=(n,)*dim, extent=(480.,)*dim, dtype=np.float64)
    model = SimpleNamespace(dim=dim, b=1, space_dimensions=grid.dimensions)
    theta, phi = 0.5, 0.3 if dim == 3 else 0.
    wave = (2*np.pi/300)*np.arange(1, dim + 1)/dim
    r = [np.sin(theta)*np.cos(phi), np.cos(theta)]
    if dim == 3:
        r.insert(1, np.sin(theta)*np.sin(phi))
    projection = Gzz_centered_2d if dim == 2 else Gzz_centered

    for order, tolerance in [(4, 1e-4), (8, 1e-8)]:
        def field(name, order=order):
            return Function(name=name, grid=grid, space_order=order, dtype=np.float64)

        q, a, h = map(field, ('q', 'a', 'h'))
        model.theta = field('theta')
        model.theta.data[:] = theta
        if dim == 3:
            model.phi = field('phi')
            model.phi.data[:] = phi
        q.data[:] = np.cos(np.einsum('i,i...->...', wave, np.indices((n,)*dim)*10.))
        Operator([Eq(a, projection(model, q)), Eq(h, Gh_centered(model, q))])()
        interior = (slice(14, -14),)*dim
        vertical = (r @ wave)**2
        for out, factor in [(a, vertical), (h, wave @ wave - vertical)]:
            error = np.max(np.abs(out.data[interior] + factor*q.data[interior]))
            assert error < tolerance*(wave @ wave)
