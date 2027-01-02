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


@pytest.mark.parametrize("eyes", ["LEFT", "LEFT RIGHT"])
@pytest.mark.parametrize(
    "tail, keep",
    [
        ("21", False),
        ("2100 600 4", False),
        ("EFIX L 2000", False),
        ("2100 600 400 1000", True),
        ("2100 600 400 .", True),
    ],
)
def test_missing_end_trailing_line(tmp_path, eyes, tail, keep):
    """Keep complete samples when the file ends without a newline."""
    pytest.importorskip("pandas")
    path = tmp_path / "truncated.asc"
    extra = " 610 410 900" if eyes == "LEFT RIGHT" else ""
    lines = [
        f"START 2000 {eyes} SAMPLES EVENTS",
        "PUPIL AREA",
        f"EVENTS GAZE {eyes} RATE 1000",
        f"SAMPLES GAZE {eyes} RATE 1000",
        "2098 598 400 1000" + extra,
        "2099 599 400 1000" + extra,
    ]
    if keep:
        tail += extra
    elif extra and tail == "2100 600 4":
        tail = "2100 600 400 1000 610 4"
    path.write_text("\n".join([*lines, tail]))
    with pytest.warns(RuntimeWarning) as caught:
        raw = read_raw_eyelink(path, create_annotations=False)
    assert any("missing an END marker" in str(w.message) for w in caught)
    assert sum("incomplete final" in str(w.message) for w in caught) == int(not keep)
    expected = [[598, 400, 1000], [599, 400, 1000]]
    if keep:
        expected.append([600, 400, np.nan if "." in tail else 1000])
    assert_array_equal(raw.get_data()[:3].T, expected)
