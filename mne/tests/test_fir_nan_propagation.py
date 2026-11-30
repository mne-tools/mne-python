"""Regression tests for missing values during FIR filtering."""

import numpy as np
import pytest

from mne.cuda import _smart_pad
from mne.filter import _overlap_add_filter


@pytest.mark.parametrize("phase", ["zero", "linear", "zero-double"])
@pytest.mark.parametrize("n_fft", [64, 128, 256])
@pytest.mark.parametrize(
    "missing",
    [
        (),
        (0,),
        (500,),
        (999,),
        (300, 301, 302),
        (100, 500, 900),
        tuple(range(1000)),
    ],
)
def test_fir_nan_propagation(phase, n_fft, missing):
    """Check FFT filtering against direct time-domain convolution."""
    rng = np.random.default_rng(42)
    data = rng.standard_normal(1000)
    data[list(missing)] = np.nan

    h = np.array(
        [1, 2, 3, 4, 5, 4, 3, 2, 1],
        dtype=float,
    )
    h /= h.sum()

    n_edge = min(len(h), len(data)) - 1
    padded = _smart_pad(
        data,
        (n_edge, n_edge),
        "reflect_limited",
    )

    effective_h = h
    if phase == "zero-double":
        effective_h = np.convolve(h, h[::-1])

    shift = n_edge
    if phase.startswith("zero"):
        shift += (len(effective_h) - 1) // 2

    expected = np.convolve(
        padded,
        effective_h,
        mode="full",
    )[shift : shift + len(data)]

    actual = _overlap_add_filter(
        data.copy(),
        h,
        n_fft=n_fft,
        phase=phase,
    )

    np.testing.assert_array_equal(
        np.isnan(actual),
        np.isnan(expected),
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )


def test_fir_nan_other_channels():
    """Check that missing values do not affect other channels."""
    rng = np.random.default_rng(42)
    clean = rng.standard_normal((3, 1000))
    data = clean.copy()
    data[1, 500] = np.nan

    h = np.ones(9) / 9

    expected = _overlap_add_filter(clean, h)
    actual = _overlap_add_filter(data, h)

    np.testing.assert_allclose(
        actual[[0, 2]],
        expected[[0, 2]],
        rtol=1e-10,
        atol=1e-12,
    )

    assert np.isnan(actual[1]).sum() == len(h)
