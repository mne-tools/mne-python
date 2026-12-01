"""Regression tests for missing values during FIR filtering."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from mne.cuda import _smart_pad
from mne.filter import _overlap_add_filter


@pytest.mark.parametrize("phase", ["zero", "linear", "zero-double"])
@pytest.mark.parametrize(
    "missing, n_fft",
    [
        ([], 64),
        ([0], 64),
        ([500], 128),
        ([999], 256),
        ([300, 301, 302], 64),
        (slice(None), 128),
    ],
)
def test_fir_nan_propagation(phase, missing, n_fft):
    """Compare FFT filtering with direct convolution."""
    rng = np.random.default_rng(42)
    data = rng.standard_normal(1000)
    data[missing] = np.nan
    h = np.ones(9) / 9

    n_edge = len(h) - 1
    padded = _smart_pad(data, (n_edge, n_edge), "reflect_limited")

    effective_h = np.convolve(h, h[::-1]) if phase == "zero-double" else h
    shift = n_edge
    if phase.startswith("zero"):
        shift += (len(effective_h) - 1) // 2

    expected = np.convolve(padded, effective_h)[shift : shift + len(data)]
    actual = _overlap_add_filter(data.copy(), h, n_fft=n_fft, phase=phase)

    assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True)


def test_fir_nan_other_channels():
    """Ensure missing samples do not affect other channels."""
    rng = np.random.default_rng(42)
    clean = rng.standard_normal((3, 1000))
    data = clean.copy()
    data[1, 500] = np.nan
    h = np.ones(9) / 9

    expected = _overlap_add_filter(clean, h)
    actual = _overlap_add_filter(data, h)

    assert_allclose(actual[[0, 2]], expected[[0, 2]])
    assert np.isnan(actual[1]).sum() == len(h)
