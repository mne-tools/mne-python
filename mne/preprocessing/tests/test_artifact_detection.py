# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mne import Annotations, create_info, events_from_annotations
from mne.chpi import read_head_pos
from mne.datasets import testing
from mne.io import RawArray, read_raw_fif
from mne.preprocessing import (
    annotate_break,
    annotate_movement,
    annotate_muscle_zscore,
    compute_average_dev_head_t,
)
from mne.tests.test_annotations import _assert_annotations_equal
from mne.transforms import angle_distance_between_rigid, quat_to_rot, rot_to_quat
from mne.utils import catch_logging

data_path = testing.data_path(download=False)
sss_path = data_path / "SSS"
pos_fname = sss_path / "test_move_anon_raw.pos"
raw_fname = sss_path / "test_move_anon_raw.fif"


@testing.requires_testing_data
@pytest.mark.parametrize("meas_date", (None, "orig"))
def test_movement_annotation_head_correction(meas_date):
    """Test correct detection movement artifact and dev_head_t."""
    raw = read_raw_fif(raw_fname, allow_maxshield="yes").load_data()
    pos = read_head_pos(pos_fname)
    if meas_date is None:
        raw.set_meas_date(None)
    else:
        assert meas_date == "orig"
    raw_unannot = raw.copy()

    # Check 5 rotation segments are detected
    annot_rot, [] = annotate_movement(raw, pos, rotation_velocity_limit=5)
    assert annot_rot.orig_time == raw.info["meas_date"]
    assert annot_rot.duration.size == 5

    # Check 2 translation vel. segments are detected
    annot_tra, [] = annotate_movement(raw, pos, translation_velocity_limit=0.05)
    assert annot_tra.duration.size == 2

    # Check 1 movement distance segment is detected
    annot_dis, _ = annotate_movement(raw, pos, mean_distance_limit=0.02)
    assert annot_dis.duration.size == 1

    # Check correct trans mat
    annot_all_2 = annotate_movement(
        raw,
        pos,
        rotation_velocity_limit=5,
        translation_velocity_limit=0.05,
        mean_distance_limit=0.02,
    )[0]
    assert (
        annot_rot.orig_time
        == annot_tra.orig_time
        == annot_dis.orig_time
        == raw.info["meas_date"]
    )
    annot_all = annot_rot + annot_tra + annot_dis
    _assert_annotations_equal(annot_all_2, annot_all)
    assert annot_all.orig_time == raw.info["meas_date"]
    raw.set_annotations(annot_all)
    dev_head_t = compute_average_dev_head_t(raw, pos)["trans"]

    dev_head_t_ori = np.array(
        [
            [0.99552112, -0.09042172, 0.02759744, 0.00698271],
            [0.09321412, 0.98752026, -0.12694432, -0.0159098],
            [-0.01577451, 0.12894822, 0.99152585, 0.07258289],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    assert_allclose(dev_head_t_ori, dev_head_t, rtol=1e-5, atol=0)

    with pytest.raises(ValueError, match="Number of .* must match .*"):
        compute_average_dev_head_t([raw], [pos] * 2)
    # Using two identical ones should be identical ...
    dev_head_t_double = compute_average_dev_head_t([raw] * 2, [pos] * 2)["trans"]
    assert_allclose(dev_head_t, dev_head_t_double)
    # ... unannotated and annotated versions differ ...
    dev_head_t_unannot = compute_average_dev_head_t(raw_unannot, pos)["trans"]
    rot_tol = 1.5e-3
    mov_tol = 1e-3
    assert not np.allclose(
        dev_head_t_unannot[:3, :3],
        dev_head_t[:3, :3],
        atol=rot_tol,
        rtol=0,
    )
    assert not np.allclose(
        dev_head_t_unannot[:3, 3],
        dev_head_t[:3, 3],
        atol=mov_tol,
        rtol=0,
    )
    # ... and Averaging the two is close to (but not identical!) to operating on the two
    # files. Note they shouldn't be identical because there are more time points
    # included in the unannotated version!
    dev_head_t_naive = np.eye(4)
    dev_head_t_naive[:3, :3] = quat_to_rot(
        np.mean(
            rot_to_quat(np.array([dev_head_t[:3, :3], dev_head_t_unannot[:3, :3]])),
            axis=0,
        )
    )
    dev_head_t_naive[:3, 3] = np.mean(
        [dev_head_t[:3, 3], dev_head_t_unannot[:3, 3]], axis=0
    )
    dev_head_t_combo = compute_average_dev_head_t([raw, raw_unannot], [pos] * 2)[
        "trans"
    ]
    unit_kw = dict(distance_units="mm", angle_units="deg")
    deg_annot_combo, mm_annot_combo = angle_distance_between_rigid(
        dev_head_t,
        dev_head_t_combo,
        **unit_kw,
    )
    deg_unannot_combo, mm_unannot_combo = angle_distance_between_rigid(
        dev_head_t_unannot,
        dev_head_t_combo,
        **unit_kw,
    )
    deg_annot_unannot, mm_annot_unannot = angle_distance_between_rigid(
        dev_head_t,
        dev_head_t_unannot,
        **unit_kw,
    )
    deg_combo_naive, mm_combo_naive = angle_distance_between_rigid(
        dev_head_t_combo,
        dev_head_t_naive,
        **unit_kw,
    )
    # combo<->naive closer than combo<->annotated closer than annotated<->unannotated
    assert 0.05 < deg_combo_naive < deg_annot_combo < deg_annot_unannot < 1.5
    assert 0.1 < mm_combo_naive < mm_annot_combo < mm_annot_unannot < 2
    # combo<->naive closer than combo<->unannotated closer than annotated<->unannotated
    assert 0.05 < deg_combo_naive < deg_unannot_combo < deg_annot_unannot < 1.5
    assert 0.12 < mm_combo_naive < mm_unannot_combo < mm_annot_unannot < 2.0

    # Smoke test skipping time due to previous annotations.
    raw.set_annotations(Annotations([raw.times[0]], 0.1, "bad"))
    annot_dis, _ = annotate_movement(raw, pos, mean_distance_limit=0.02)
    assert annot_dis.duration.size == 1

    # really far should warn
    pos[:, 4] += 5
    with pytest.warns(RuntimeWarning, match="Implausible head position"):
        compute_average_dev_head_t(raw, pos)


@testing.requires_testing_data
@pytest.mark.parametrize("meas_date", (None, "orig"))
def test_muscle_annotation(meas_date, events):
    """Test correct detection muscle artifacts."""
    raw = read_raw_fif(raw_fname, allow_maxshield="yes").load_data()
    if meas_date is None:
        raw.set_meas_date(None)
    notch_freqs = np.array([50, 110, 150])
    raw.notch_filter(notch_freqs, notch_widths=notch_freqs / 200.0)
    # Check 2 muscle segments are detected
    annot_muscle, scores = annotate_muscle_zscore(raw, ch_type="mag", threshold=10)
    assert annot_muscle.orig_time == raw.info["meas_date"]
    onset = annot_muscle.onset * raw.info["sfreq"]
    if meas_date is not None:
        onset -= raw.first_samp
    onset = onset.astype(int)
    assert_array_equal(scores[onset].astype(int), np.array([23, 10]))
    assert annot_muscle.duration.size == 2
    # Bad channels are excluded
    raw.info["bads"] = ["MEG0111"]
    _, scores_bads = annotate_muscle_zscore(raw, ch_type="mag", threshold=10)
    raw_drop = raw.copy().drop_channels(raw.info["bads"])
    _, scores_drop = annotate_muscle_zscore(raw_drop, ch_type="mag", threshold=10)
    assert_allclose(scores_bads, scores_drop)
    raw.set_annotations(annot_muscle)


@testing.requires_testing_data
@pytest.mark.parametrize("meas_date", (None, "orig"))
def test_muscle_annotation_without_meeg_data(meas_date):
    """Call annotate_muscle_zscore with data without meg or eeg."""
    raw = read_raw_fif(raw_fname, allow_maxshield="yes")
    if meas_date is None:
        raw.set_meas_date(None)
    raw.crop(0, 0.1).load_data()
    raw.pick("stim")
    with pytest.raises(ValueError, match="No M/EEG channel types found"):
        annotate_muscle_zscore(raw, threshold=10)


def test_muscle_annotation_cuda():
    """Test muscle annotation with CUDA filtering and Hilbert transform."""
    rng = np.random.default_rng(0)
    raw = RawArray(rng.standard_normal((3, 1000)), create_info(3, 200.0, "eeg"))
    annotations, scores = annotate_muscle_zscore(
        raw,
        threshold=100,
        ch_type="eeg",
        filter_freq=(20, 40),
        n_jobs="cuda",
    )
    assert len(annotations) == 0
    assert scores.shape == (raw.n_times,)
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("meas_date", (None, "orig"))
@testing.requires_testing_data
def test_annotate_breaks(meas_date):
    """Test annotate_breaks."""
    raw = read_raw_fif(raw_fname, allow_maxshield="yes")
    if meas_date is None:
        raw.set_meas_date(None)

    annots = Annotations(
        onset=[12, 15, 16, 20, 21],
        duration=[1, 1, 1, 2, 0.5],
        description=["test"],
        orig_time=raw.info["meas_date"],
    )

    if raw.info["meas_date"] is None:
        annots.onset -= raw.first_time

    raw.set_annotations(annots)

    min_break_duration = 0.5
    t_start_after_previous = 0.1
    t_stop_before_next = 0.1

    expected_onsets = np.array(
        [
            raw.first_time,
            13 + t_start_after_previous,
            17 + t_start_after_previous,
            22 + t_start_after_previous,
        ]
    )

    if raw.info["meas_date"] is None:
        expected_onsets -= raw.first_time

    expected_durations = np.array(
        [
            12 - raw.first_time - t_stop_before_next,
            15 - 13 - t_start_after_previous - t_stop_before_next,
            20 - 17 - t_start_after_previous - t_stop_before_next,
            raw._last_time - 22 - t_start_after_previous,
        ]
    )

    break_annots = annotate_break(
        raw=raw,
        min_break_duration=min_break_duration,
        t_start_after_previous=t_start_after_previous,
        t_stop_before_next=t_stop_before_next,
    )

    assert break_annots.orig_time == raw.info["meas_date"]
    assert_allclose(break_annots.onset, expected_onsets)
    assert_allclose(break_annots.duration, expected_durations)
    assert all(description == "BAD_break" for description in break_annots.description)

    # try setting the annotations, this should not omit anything
    raw.set_annotations(break_annots)
    current_annotations = raw.annotations
    if raw.info["meas_date"] is None:
        current_annotations.onset -= raw.first_time
    raw.set_annotations(current_annotations + break_annots)

    # reset before next test
    raw.set_annotations(annots)

    # `ignore` parameter should be respected
    raw.annotations.description[0] = "BAD_"
    break_annots = annotate_break(
        raw=raw,
        min_break_duration=min_break_duration,
        t_start_after_previous=t_start_after_previous,
        t_stop_before_next=t_stop_before_next,
    )

    assert_allclose(break_annots.onset, expected_onsets[[True, False, True, True]])
    assert_allclose(
        break_annots.duration,
        [15 - raw.first_time - t_stop_before_next] + list(expected_durations[2:]),
    )

    # try setting the annotations, this should not omit anything
    raw.set_annotations(break_annots)
    current_annotations = raw.annotations
    if raw.info["meas_date"] is None:
        current_annotations.onset -= raw.first_time
    raw.set_annotations(current_annotations + break_annots)

    # Restore annotations for next test
    raw.set_annotations(annots)
    raw.annotations.description[0] = "test"

    # Test with events
    events, _ = events_from_annotations(raw=raw)
    raw.set_annotations(None)

    expected_onsets = np.array(
        [
            raw.first_time,
            12 + t_start_after_previous,
            15 + t_start_after_previous,
            16 + t_start_after_previous,
            20 + t_start_after_previous,
            21 + t_start_after_previous,
        ]
    )

    expected_durations = np.array(
        [
            12 - raw.first_time - t_stop_before_next,
            15 - 12 - t_start_after_previous - t_stop_before_next,
            16 - 15 - t_start_after_previous - t_stop_before_next,
            20 - 16 - t_start_after_previous - t_stop_before_next,
            21 - 20 - t_start_after_previous - t_stop_before_next,
            raw._last_time - 21 - t_start_after_previous,
        ]
    )

    break_annots = annotate_break(
        raw=raw,
        events=events,
        min_break_duration=min_break_duration,
        t_start_after_previous=t_start_after_previous,
        t_stop_before_next=t_stop_before_next,
    )

    if raw.info["meas_date"] is None:
        expected_onsets -= raw.first_time

    assert_allclose(break_annots.onset, expected_onsets)
    assert_allclose(break_annots.duration, expected_durations)

    # try setting the annotations, this should not omit anything
    raw.set_annotations(break_annots)
    current_annotations = raw.annotations
    if raw.info["meas_date"] is None:
        current_annotations.onset -= raw.first_time
    raw.set_annotations(current_annotations + break_annots)

    # reset before next test
    raw.set_annotations(annots)

    # Not finding any break periods
    break_annots = annotate_break(
        raw=raw,
        events=events,
        min_break_duration=1000,
    )

    assert len(break_annots) == 0

    # Implausible parameters (would produce break annot of duration < 0)
    with pytest.raises(ValueError, match="must be greater than 0"):
        annotate_break(
            raw=raw,
            min_break_duration=5,
            t_start_after_previous=5,
            t_stop_before_next=5,
        )

    # Empty events array
    with pytest.raises(ValueError, match="events array must not be empty"):
        annotate_break(raw=raw, events=np.array([]))

    # Invalid `ignore` value
    with pytest.raises(TypeError, match="must be an instance of str"):
        annotate_break(raw=raw, ignore=("foo", 1))

    # No annotations to work with
    raw.set_annotations(None)
    with pytest.raises(ValueError, match="Could not find.*annotations"):
        annotate_break(raw=raw)


@pytest.mark.parametrize("start_after", (3, -20))
def test_annotate_breaks_logging(start_after):
    """Test reporting of detected and annotated break periods."""
    raw = RawArray(
        np.zeros((1, 5201)),
        create_info(1, 100.0, "eeg"),
    )
    raw.set_annotations(Annotations([16, 34], [1, 1], ["stimulus"]))

    with catch_logging() as log:
        breaks = annotate_break(
            raw,
            min_break_duration=15,
            t_start_after_previous=start_after,
            t_stop_before_next=5,
            verbose=True,
        )

    if start_after == 3:
        assert_allclose(breaks.onset, [0, 20, 38])
        assert_allclose(breaks.duration, [11, 9, 14])
    else:
        assert_allclose(breaks.onset, [-3, 0, 15])
        assert_allclose(breaks.duration, [32, 11, 37])

    output = log.getvalue()
    assert "Detected 3 break periods" in output

    expected = (
        "0.0 – 16.0 s [16.0 s] --> Annotating range: 0.0 – 11.0 s [11.0 s]",
        "17.0 – 34.0 s [17.0 s] --> Annotating range: 20.0 – 29.0 s [9.0 s]",
        "35.0 – 52.0 s [17.0 s] --> Annotating range: 38.0 – 52.0 s [14.0 s]",
    )
    if start_after == -20:
        expected = (
            expected[0],
            "17.0 – 34.0 s [17.0 s] --> Annotating range: -3.0 – 29.0 s [32.0 s]",
            "35.0 – 52.0 s [17.0 s] --> Annotating range: 15.0 – 52.0 s [37.0 s]",
        )
    for line in expected:
        assert line in output
