"""Test recovery of incomplete EyeLink recording blocks."""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from mne.io import read_raw_eyelink


@pytest.mark.parametrize("sfreq", [250, 500, 1000])
@pytest.mark.parametrize("calibration", [False, True])
@pytest.mark.parametrize("missing", [(0,), (1,), (2,), (0, 1)])
def test_missing_end(tmp_path, sfreq, calibration, missing):
    """Recover samples from recording blocks missing END markers."""
    pytest.importorskip("pandas")
    step = 1000 / sfreq
    valid, malformed = [], []

    for i, start in enumerate((1000, 2000, 3000)):
        block = [
            f"START {start} LEFT SAMPLES EVENTS",
            "PUPIL AREA",
            f"EVENTS GAZE LEFT RATE {sfreq}",
            f"SAMPLES GAZE LEFT RATE {sfreq}",
            f"MSG {start} Recording started",
        ]
        block += [f"{start + j * step:g} {500 + j} 400 1000" for j in range(100)]
        end = f"END {start + 100 * step:g} SAMPLES EVENTS"
        valid.extend([*block, end])
        malformed.extend(block)
        if i not in missing:
            malformed.append(end)
        elif calibration:
            malformed.extend(
                [
                    ">>>>>>> CALIBRATION (HV5,P-CR) FOR LEFT:",
                    f"MSG {start + 500} !CAL Calibration points:",
                    "400.06 -3.604 107.47 -0.12785 -0.13718",
                ]
            )

    def read(lines, name):
        path = tmp_path / name
        path.write_text("\n".join(lines) + "\n")
        return read_raw_eyelink(path, create_annotations=["messages"])

    expected = read(valid, "valid.asc")
    with pytest.warns(RuntimeWarning, match="missing an END marker"):
        actual = read(malformed, "malformed.asc")

    assert actual.ch_names == expected.ch_names
    assert actual.info["sfreq"] == sfreq
    assert_array_equal(actual.get_data(), expected.get_data())
    assert_array_equal(actual.times, expected.times)
    for attr in ("description", "onset", "duration"):
        assert_array_equal(
            getattr(actual.annotations, attr),
            getattr(expected.annotations, attr),
        )
    assert actual._raw_extras[0]["n_blocks"] == 3
    assert_array_equal(np.isfinite(actual.get_data()).sum(axis=1), [300, 300, 300])
