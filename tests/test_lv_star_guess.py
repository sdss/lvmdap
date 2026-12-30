"""Star guess of the Local Volume refit: rings, threshold, flags and the subtracted spectrum."""
import numpy as np
import pytest
from astropy.table import Table

from lvmdap._cmdline import dap_clean_st_mw as tool


def run(monkeypatch, frac, n_ring=6, star_fibers=(0,), dip=False, chi2=None):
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
    guess, fallback = tool.subtract_star_guess('unused', stars, pt, flux, stellar, 1.0, chi2=chi2)
    assert seen == [1]  # only the star with parallax >= 5 sigma
    return (pt, flux, guess) if chi2 is None else (pt, flux, guess, fallback, stellar)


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


@pytest.mark.parametrize('ring, falls', [
    ([1, 1, 1, 9, 9, 9], False),        # median 5: accepted
    ([9, 9, 9, 9, 1, 1], True),         # median 9
    ([1, 1, 1, 1, 1, np.nan], True),    # unknown quality
])
def test_bad_neighbor_fits_go_to_the_template(monkeypatch, ring, falls):
    pt, flux, guess, fallback, stellar = run(
        monkeypatch, 0.8, chi2=(np.r_[1.0, ring], 5.0))
    assert fallback[0] == falls and not fallback[1:].any()
    assert pt['cleaned'][0] != falls and pt['gaia_clean_warning'][0] == 0
    assert np.allclose(flux[0], 10.5 if falls else 2.5)

    calls = []

    def fit(flags, only):
        calls.append(only.copy())
        flux[only] -= 7.0
        flags['cleaned'] = only
        flags['gaia_clean_warning'] = np.zeros(len(flags), np.int16)

    tool.template_star_fallback(fit, fallback, pt, flux, stellar, guess)
    assert len(calls) == falls
    assert pt['cleaned'][0] and pt['gaia_clean_method'][0] == (2 if falls else 1)
    assert (pt['gaia_clean_method'][1:] == 0).all() and not pt['cleaned'][1:].any()
    assert np.allclose(guess[0], 7.0 if falls else 8.0)
    assert np.isclose(pt['gaia_frac'][0], 0.7 if falls else 0.8)


def test_failed_template_is_flagged(monkeypatch):
    pt, flux, guess, fallback, stellar = run(monkeypatch, 0.8, chi2=(np.full(7, 9.0), 5.0))

    def fit(flags, only):
        flags['cleaned'] = np.zeros(len(flags), bool)
        flags['gaia_clean_warning'] = only.astype(np.int16)

    tool.template_star_fallback(fit, fallback, pt, flux, stellar, guess)
    assert not pt['cleaned'][0] and pt['gaia_clean_warning'][0] == 1
    assert pt['gaia_clean_method'][0] == 0 and not guess[0].any() and np.allclose(flux[0], 10.5)


def test_settings():
    assert tool.star_cleaning_settings({}) == ('guess', 2.0)
    assert tool.star_cleaning_settings(dict(lv_star_cleaning_method=None,
                                            lv_star_guess_chi2_factor=None)) == ('guess', None)
    assert tool.star_cleaning_settings(dict(lv_star_cleaning_method='template'))[0] == 'template'
    with pytest.raises(ValueError, match='must be guess or template, not median'):
        tool.star_cleaning_settings(dict(lv_star_cleaning_method='median'))


def test_chi2_limit_follows_the_identifiers():
    rsp = Table(dict(id=['c', 'a', 'b'], MIN_CHISQ=[3.0, 1.0, np.nan]))
    values, limit = tool.neighbor_chi2_limit(rsp, ['a', 'b', 'c', 'd'], 2.0)
    assert np.allclose(values, [1, np.nan, 3, np.nan], equal_nan=True) and limit == 4.0
