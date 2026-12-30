"""Star guess of the Local Volume refit: rings, threshold, flags and the subtracted spectrum."""
import numpy as np
import pytest
from astropy.table import Table

from lvmdap._cmdline import dap_clean_st_mw as tool


def run(monkeypatch, frac, n_ring=6, star_fibers=(0,), dip=False):
    """Fiber 0 surrounded by a ring of ``n_ring`` fibers at the same distance."""
    n, nw = n_ring + 1, 50
    angle = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    step = 35.3 / 3600
    pt = Table(dict(fiberid=np.arange(1, n + 1), ra=np.r_[10.0, 10 + step * np.cos(angle)],
                    dec=np.r_[0.0, step * np.sin(angle)], gaia_frac=np.full(n, frac)))
    stars = Table(dict(parallax=[10.0, 1.0], parallax_error=[1.0, 1.0]))
    seen = []

    def pairs(pt, foreground, radii, seeing):
        seen.append(len(foreground))
        index = np.asarray(star_fibers, dtype=int)
        return index, np.zeros(index.size, dtype=int), None, None

    monkeypatch.setattr(tool.gaia_stars, 'pairs', pairs)
    monkeypatch.setattr(tool.gaia_stars, 'fiber_radii', lambda *a: np.full(n, 17.65))
    monkeypatch.setattr(tool, 'fiber_adjacency', lambda f: {
        1: set(range(2, n + 1)), **{i: {1} for i in range(2, n + 1)}})
    stellar = np.full((n, nw), 2.0)
    stellar[0] = 10.0
    if dip:
        stellar[0, :5] = 1.0
    flux = stellar + 0.5
    guess = tool.subtract_star_guess('unused', stars, pt, flux, stellar, 1.0)
    assert seen == [1]  # only the star with parallax >= 5 sigma
    return pt, flux, guess


def test_bright_star_is_subtracted(monkeypatch):
    pt, flux, guess = run(monkeypatch, 0.8)
    assert np.allclose(guess[0], 8.0) and np.allclose(guess[1:], 0)
    assert np.allclose(flux, 2.5)  # the rest of the observed spectrum is kept
    assert pt['cleaned'][0] and pt['gaia_mw_star'][0] and pt['gaia_clean_warning'][0] == 0
    assert np.isclose(pt['gaia_frac'][0], 0.8) and np.allclose(pt['gaia_frac'][1:], 0)


def test_negative_guess_is_zero(monkeypatch):
    _, flux, guess = run(monkeypatch, 0.8, dip=True)
    assert np.allclose(guess[0, :5], 0) and np.allclose(flux[0, :5], 1.5)


def test_faint_star_is_left_without_warning(monkeypatch):
    pt, flux, guess = run(monkeypatch, 0.1)
    assert not guess.any() and np.allclose(flux[0], 10.5)
    assert not pt['cleaned'][0] and pt['gaia_clean_warning'][0] == 0 and pt['gaia_frac'][0] == 0


@pytest.mark.parametrize('frac, n_ring, star_fibers', [
    (np.nan, 6, (0,)),       # no catalogue fraction
    (0.8, 2, (0,)),          # fewer than three neighbors
    (0.8, 4, (0, 1, 2)),     # neighbors with stars do not count
])
def test_not_cleaned_is_flagged(monkeypatch, frac, n_ring, star_fibers):
    pt, flux, guess = run(monkeypatch, frac, n_ring, star_fibers)
    assert not guess[0].any() and np.allclose(flux[0], 10.5)
    assert not pt['cleaned'][0] and pt['gaia_clean_warning'][0] == 1


def test_three_neighbors_are_enough(monkeypatch):
    pt, _, _ = run(monkeypatch, 0.8, n_ring=3)
    assert pt['cleaned'][0]
