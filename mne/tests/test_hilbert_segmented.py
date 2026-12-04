"""Test segmented Hilbert transformation."""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.signal import hilbert

from mne import EpochsArray, EvokedArray, SourceEstimate, create_info
from mne.filter import _my_hilbert, next_fast_len
from mne.io import RawArray


@pytest.mark.parametrize("envelope", [False, True])
@pytest.mark.parametrize("kind", ["raw", "epochs", "evoked", "stc"])
def test_segmented_hilbert(kind, envelope):
    """Test missing samples and clean channels across containers."""
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 1000))

    data[0, 200:300] = np.nan
    data[0, 600:650] = np.nan
    data[1] = np.nan
    data[2, 0] = np.inf
    data[2, -1] = -np.inf

    info = create_info(4, 500.0, "eeg")

    if kind == "raw":
        inst = RawArray(data, info)
    elif kind == "epochs":
        data = np.stack([data, data.copy()])
        data[1, 0, 400:450] = np.nan
        inst = EpochsArray(data, info)
    elif kind == "evoked":
        inst = EvokedArray(data, info)
    else:
        inst = SourceEstimate(data, [np.arange(2), np.arange(2)], 0, 0.002)

    result = inst.copy().apply_hilbert(
        envelope=envelope,
        nan_policy="segment",
    )

    got = result.get_data() if kind in ("raw", "epochs") else result.data

    valid = np.isfinite(data)

    assert got.shape == data.shape
    assert_array_equal(np.isfinite(got), valid)
    assert np.isnan(got[~valid]).all()

    expected = _my_hilbert(
        data[..., 3, :],
        n_fft=next_fast_len(data.shape[-1]),
        envelope=envelope,
    )

    assert_allclose(got[..., 3, :], expected)

    if not envelope:
        assert_allclose(got.real[valid], data[valid], atol=1e-12)


@pytest.mark.parametrize("envelope", [False, True])
def test_segmented_hilbert_clean(envelope):
    """Test compatibility with the existing clean-signal transform."""
    rng = np.random.default_rng(42)
    raw = RawArray(
        rng.normal(size=(3, 997)),
        create_info(3, 500.0, "eeg"),
    )

    expected = raw.copy().apply_hilbert(envelope=envelope)

    got = raw.copy().apply_hilbert(
        envelope=envelope,
        nan_policy="segment",
    )

    assert_allclose(got.get_data(), expected.get_data())


def test_segmented_hilbert_options():
    """Test default propagation and unsupported options."""
    data = np.ones((2, 1000))
    data[0, 500] = np.nan

    raw = RawArray(data, create_info(2, 500.0, "eeg"))

    default = raw.copy().apply_hilbert()
    assert np.isnan(default.get_data()[0]).all()

    with pytest.raises(ValueError, match="nan_policy"):
        raw.copy().apply_hilbert(nan_policy="invalid")

    with pytest.raises(ValueError, match="n_fft"):
        raw.copy().apply_hilbert(nan_policy="segment", n_fft=2048)

    with pytest.raises(ValueError, match="CPU"):
        raw.copy().apply_hilbert(nan_policy="segment", n_jobs="cuda")


def test_segmented_hilbert_parallel():
    """Test parallel processing and channel selection."""
    rng = np.random.default_rng(42)
    data = rng.normal(size=(3, 1000))
    data[0, 200:300] = np.nan
    data[1, 400:500] = np.nan

    raw = RawArray(data, create_info(3, 500.0, "eeg"))

    kwargs = dict(
        picks=[0, 1],
        envelope=True,
        nan_policy="segment",
    )

    serial = raw.copy().apply_hilbert(n_jobs=1, **kwargs)
    parallel = raw.copy().apply_hilbert(n_jobs=2, **kwargs)

    assert_allclose(
        serial.get_data(),
        parallel.get_data(),
        equal_nan=True,
    )
    assert_array_equal(parallel.get_data()[2], data[2])


@pytest.mark.parametrize("envelope", [False, True])
def test_segmented_hilbert_values(envelope):
    """Compare finite segments against independent SciPy transforms."""
    rng = np.random.default_rng(42)
    data = rng.normal(size=997)
    data[100:200] = np.nan
    data[201:300] = np.nan
    data[600:700] = np.nan

    raw = RawArray(data[None, :].copy(), create_info(1, 500.0, "eeg"))
    got = raw.apply_hilbert(envelope=envelope, nan_policy="segment").get_data()[0]

    for start, stop in [
        (0, 100),
        (200, 201),
        (300, 600),
        (700, 997),
    ]:
        segment = data[start:stop]
        expected = hilbert(segment, N=next_fast_len(len(segment)))[: len(segment)]

        if envelope:
            expected = np.abs(expected)

        assert_allclose(got[start:stop], expected, atol=1e-12)

    assert np.isnan(got[~np.isfinite(data)]).all()
