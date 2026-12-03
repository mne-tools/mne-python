# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

"""Tests for channelwise muscle artifact detection."""

from datetime import UTC

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.signal import butter, sosfiltfilt

from mne import create_info
from mne.io import RawArray
from mne.preprocessing import annotate_muscle_zscore


def _make_muscle_raw(affected=1, start=5000, stop=7500):
    """Create EEG containing simulated high-frequency artifacts."""
    rng = np.random.default_rng(42)
    sfreq = 500.0
    data = rng.normal(0, 3e-6, (16, 15000))
    sos = butter(4, (110, 140), fs=sfreq, btype="bandpass", output="sos")
    artifact = sosfiltfilt(sos, rng.standard_normal((affected, stop - start)), axis=-1)
    artifact *= 30e-6 / artifact.std(axis=-1, keepdims=True)
    data[:affected, start:stop] += artifact
    names = [f"EEG{i:03d}" for i in range(len(data))]
    return RawArray(data, create_info(names, sfreq, "eeg"), verbose=False)


@pytest.fixture
def muscle_raw():
    """Create EEG with a focal artifact."""
    return _make_muscle_raw()


def test_muscle_channelwise_focal(muscle_raw):
    """Detect focal muscle activity."""
    annot, scores = annotate_muscle_zscore(
        muscle_raw, method="channelwise", threshold=1.25
    )

    assert scores.shape == (16, muscle_raw.n_times)
    assert np.isfinite(scores).all()
    assert len(annot) > 0

    assert (scores[0, 5250:7250] > 1.25).mean() > 0.8
    assert (scores[1:] > 1.25).mean() < 0.05

    assert any("EEG000" in names for names in annot.ch_names)


def test_muscle_channelwise_default(muscle_raw):
    """Preserve existing default behaviour."""
    annot_default, scores_default = annotate_muscle_zscore(muscle_raw)

    annot_global, scores_global = annotate_muscle_zscore(muscle_raw, method="global")

    assert_allclose(scores_default, scores_global)
    assert annot_default == annot_global
    assert scores_default.shape == (muscle_raw.n_times,)


def test_muscle_channelwise_bad_channels(muscle_raw):
    """Exclude channels marked as bad."""
    muscle_raw.info["bads"] = ["EEG000"]

    annot, scores = annotate_muscle_zscore(
        muscle_raw, method="channelwise", threshold=2
    )

    assert scores.shape == (15, muscle_raw.n_times)

    assert all("EEG000" not in names for names in annot.ch_names)


def test_muscle_channelwise_no_mutation(muscle_raw):
    """Preserve the original recording."""
    original = muscle_raw.get_data().copy()

    annotate_muscle_zscore(muscle_raw, method="channelwise")

    assert_allclose(muscle_raw.get_data(), original, rtol=0, atol=0)


def test_muscle_channelwise_invalid_method(muscle_raw):
    """Reject invalid detection methods."""
    with pytest.raises(ValueError, match="method"):
        annotate_muscle_zscore(muscle_raw, method="invalid")


@pytest.mark.parametrize("channel_specific", [True, False])
@pytest.mark.parametrize("cropped", [True, False])
@pytest.mark.parametrize("with_meas_date", [True, False])
def test_muscle_channelwise_annotations(
    muscle_raw, channel_specific, cropped, with_meas_date
):
    """Preserve valid samples outside existing bad annotations."""
    from datetime import datetime

    from mne import Annotations

    raw = muscle_raw.copy()

    if with_meas_date:
        raw.set_meas_date(datetime(2020, 1, 1, tzinfo=UTC))

    if cropped:
        raw.crop(tmin=2, tmax=22)

    kwargs = {}
    if channel_specific:
        kwargs["ch_names"] = [[raw.ch_names[0]]]

    raw.set_annotations(Annotations([5], [2], ["BAD_existing"], **kwargs))

    _, scores = annotate_muscle_zscore(raw, method="channelwise", threshold=2)

    expected = np.zeros(scores.shape, dtype=bool)
    if channel_specific:
        expected[0, 2500:3500] = True
    else:
        expected[:, 2500:3500] = True

    np.testing.assert_array_equal(np.isnan(scores), expected)


def test_muscle_channelwise_all_rejected(muscle_raw):
    """Handle recordings containing no valid samples."""
    from mne import Annotations

    muscle_raw.set_annotations(
        Annotations(
            [0],
            [muscle_raw.n_times / muscle_raw.info["sfreq"]],
            ["BAD_existing"],
        )
    )

    annot, scores = annotate_muscle_zscore(
        muscle_raw, method="channelwise", threshold=2
    )

    assert np.isnan(scores).all()
    assert len(annot) == 0


@pytest.mark.parametrize("affected", [1, 16])
def test_muscle_channelwise_baseline_persistent(affected):
    """Detect persistent artifacts using a clean reference."""
    raw = _make_muscle_raw(affected, start=2500, stop=14500)
    names = raw.ch_names

    annot, scores = annotate_muscle_zscore(
        raw,
        method="channelwise",
        baseline=(0, 4),
        threshold=6,
    )

    assert scores.shape == (len(names), raw.n_times)
    assert np.isfinite(scores).all()
    assert (scores[:affected, 3000:14000] > 6).mean() > 0.9
    assert (scores[:, 500:1500] > 6).mean() < 0.01

    detected = {name for channels in annot.ch_names for name in channels}

    assert detected == set(names[:affected])
    assert set(annot.description) == {"BAD_muscle"}
    assert np.all(annot.duration > 0)


@pytest.mark.parametrize(
    "baseline",
    [(-5, -1), (5, 2), (40, 50), (0, 0), (np.nan, 4), (0, np.inf)],
)
def test_muscle_channelwise_invalid_baseline(muscle_raw, baseline):
    """Reject invalid reference intervals."""
    with pytest.raises(ValueError):
        annotate_muscle_zscore(
            muscle_raw,
            method="channelwise",
            baseline=baseline,
        )


def test_muscle_channelwise_baseline_global(muscle_raw):
    """Reject reference intervals with the global method."""
    with pytest.raises(ValueError, match="baseline"):
        annotate_muscle_zscore(
            muscle_raw,
            baseline=(0, 4),
        )


def test_muscle_channelwise_baseline_flat():
    """Reject reference intervals with zero standard deviation."""
    import mne

    raw = mne.io.RawArray(
        np.zeros((2, 5000)),
        mne.create_info(["EEG001", "EEG002"], 500, "eeg"),
    )

    with pytest.raises(ValueError, match="standard deviation"):
        annotate_muscle_zscore(
            raw,
            method="channelwise",
            baseline=(0, 4),
        )
