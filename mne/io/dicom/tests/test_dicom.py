# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import datetime as dt
import io

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mne import Annotations
from mne._fiff.constants import FIFF
from mne.datasets import testing
from mne.filter import resample
from mne.io import read_raw, read_raw_dicom
from mne.io.tests.test_raw import _test_raw_reader

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import (  # noqa: E402
    DeflatedExplicitVRLittleEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    generate_uid,
)

data_dir = testing.data_path(download=False) / "DICOM"
routine_fname = data_dir / "synthetic_routine_scalp_eeg.dcm"
highdensity_fname = data_dir / "synthetic_highdensity_sleep_eeg.dcm"
psg_fname = data_dir / "synthetic_polysomnography_sleep_eeg.dcm"
dicomwf_fname = data_dir / "dicomwf_0.3.0.dcm"

ROUTINE_SCALP_EEG = "1.2.840.10008.5.1.4.1.1.9.7.1"
ELECTROOCULOGRAM = "1.2.840.10008.5.1.4.1.1.9.7.3"
SLEEP_EEG = "1.2.840.10008.5.1.4.1.1.9.7.4"
DTYPES = {"SS": "<i2", "SL": "<i4", "SV": "<i8", "US": "<u2"}
# the calibration of the channels written by _channel
CORRECTION, BASELINE = 2, 10


# The files are built with pydicom alone, independently of any EEG writer.


def _code(value, scheme, meaning):
    """Return a code sequence item."""
    item = Dataset()
    item.CodeValue = value
    item.CodingSchemeDesignator = scheme
    item.CodeMeaning = meaning
    return item


def _channel(name, *, source=None, modifier=None, unit="uV", sensitivity=0.5):
    """Return a Channel Definition Sequence item: ``name`` referenced to Cz."""
    channel = Dataset()
    channel.ChannelLabel = name
    channel.ChannelSourceSequence = [_code(*(source or ("99X", "99LOCAL", name)))]
    channel.ChannelSourceModifiersSequence = [
        _code("109006", "DCM", "Differential signal"),
        _code("7:1016", "MDC", "Cz"),
    ]
    if modifier:
        channel.ChannelSourceModifiersSequence.append(_code(*modifier))
    if unit is not None:
        channel.ChannelSensitivityUnitsSequence = [_code(unit, "UCUM", unit)]
    channel.ChannelSensitivity = sensitivity
    channel.ChannelSensitivityCorrectionFactor = CORRECTION
    channel.ChannelBaseline = BASELINE
    channel.ChannelSampleSkew = 0
    channel.FilterLowFrequency = 0.5
    channel.FilterHighFrequency = 70
    return channel


def _physical(samples, sensitivity=0.5, unit=1e-6):
    """Return the physical values of the samples of channels made by _channel."""
    return (samples * sensitivity * CORRECTION + BASELINE) * unit


def _group(channels, sfreq, samples, interpretation="SS"):
    """Return a Waveform Sequence item: ``samples`` is (n_channels, n_samples)."""
    group = Dataset()
    group.MultiplexGroupLabel = "EEG"
    group.WaveformOriginality = "ORIGINAL"
    group.NumberOfWaveformChannels = len(channels)
    group.NumberOfWaveformSamples = samples.shape[1]
    group.SamplingFrequency = sfreq
    group.PowerlineFrequency = 50
    group.ChannelDefinitionSequence = channels
    group.WaveformBitsAllocated = np.dtype(DTYPES[interpretation]).itemsize * 8
    group.WaveformSampleInterpretation = interpretation
    for channel in channels:
        channel.WaveformBitsStored = group.WaveformBitsAllocated
    group.WaveformData = samples.T.astype(DTYPES[interpretation]).tobytes()
    return group


def _annotation(text, positions, range_type, channels=(1, 0), **elements):
    """Return a Waveform Annotation Sequence item (channels: (group, channel)...)."""
    item = Dataset()
    if text is not None:
        item.UnformattedTextValue = text
    item.ReferencedWaveformChannels = list(channels)
    if range_type is not None:
        item.TemporalRangeType = range_type
    if positions is not None:
        item.ReferencedSamplePositions = list(positions)
    for keyword, value in elements.items():
        setattr(item, keyword, value)
    return item


def _write(
    path,
    groups,
    *,
    annotations=(),
    sop_class=ROUTINE_SCALP_EEG,
    modality="EEG",
    syntax=ExplicitVRLittleEndian,
    **elements,
):
    """Write a DICOM waveform file, with the given (or default) elements."""
    ds = Dataset()
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, generate_uid()
    ds.Modality = modality
    ds.PatientID, ds.PatientSex, ds.PatientBirthDate = "sub-01", "F", "19900102"
    ds.AcquisitionDateTime = "20240305101112.250000"
    ds.TimezoneOffsetFromUTC = "+0100"
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.WaveformSequence = groups
    if annotations:
        ds.WaveformAnnotationSequence = list(annotations)
    for keyword, value in elements.items():
        if value is None:
            delattr(ds, keyword)
        else:
            setattr(ds, keyword, value)
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = syntax
    ds.save_as(path, enforce_file_format=True)
    return path


def _samples(n_channels, n_samples, seed=0, high=1000):
    """Return random integer samples, (n_channels, n_samples)."""
    return np.random.default_rng(seed).integers(-high, high, (n_channels, n_samples))


def _one_channel(path, channel, **elements):
    """Write a file with one channel, 100 samples at 100 Hz."""
    return _write(path, [_group([channel], 100.0, _samples(1, 100))], **elements)


def _routine(tmp_path, syntax=ExplicitVRLittleEndian, interpretation="SS"):
    """Write a Routine Scalp EEG file: 3 EEG, 1 EOG (CID 34), 1 ECG, 1 temperature.

    Cz is bad; the annotations are a point, a segment with a value (its group), and a
    segment on two channels.
    """
    channels = [
        _channel("Fz", source=("7:1008", "MDC", "Fz")),
        _channel("Cz", source=("7:1016", "MDC", "Cz")),
        _channel("Pz", source=("7:1024", "MDC", "Pz")),
        _channel("EOG left", modifier=("EOG", "DCM", "Electrooculography")),
        _channel("ECG", modifier=("ECG", "DCM", "Electrocardiography"), unit="mV"),
        _channel("Temp", unit="Cel", sensitivity=0.01),
    ]
    channels[1].ChannelStatus = "QUESTIONABLE"
    channels[5].FilterLowFrequency = None
    samples = _samples(6, 1000)
    value = _annotation(None, [201, 300], "SEGMENT", AnnotationGroupNumber=1)
    value.ConceptNameCodeSequence = [_code("trial", "99LOCAL", "trial")]
    value.NumericValue = 7
    annotations = [
        _annotation("stim", [101], "POINT"),
        _annotation("left", [201, 300], "SEGMENT", AnnotationGroupNumber=1),
        value,  # the value of "left", of the same Annotation Group Number
        _annotation("artifact", [501, 600], "SEGMENT", channels=(1, 4, 1, 5)),
    ]
    path = tmp_path / "routine.dcm"
    group = _group(channels, 250.0, samples, interpretation)
    _write(path, [group], annotations=annotations, syntax=syntax)
    return path, samples


def test_read_raw_dicom(tmp_path):
    """Test reading a DICOM EEG file: channels and samples."""
    path, samples = _routine(tmp_path)
    raw = _test_raw_reader(read_raw_dicom, fname=path)
    assert raw.ch_names == ["Fz", "Cz", "Pz", "EOG left", "ECG", "Temp"]
    assert raw.get_channel_types() == ["eeg"] * 3 + ["eog", "ecg", "temperature"]
    assert raw.info["sfreq"] == 250.0 and raw.n_times == 1000
    assert raw.info["bads"] == ["Cz"]
    assert raw.info["highpass"] == 0.5 and raw.info["lowpass"] == 70
    assert raw.info["line_freq"] == 50
    assert raw.info["chs"][5]["unit"] == FIFF.FIFF_UNIT_CEL
    expected = np.concatenate(
        [
            _physical(samples[:4]),
            _physical(samples[4:5], unit=1e-3),
            _physical(samples[5:], sensitivity=0.01, unit=1),
        ]
    )
    assert_allclose(raw.get_data(), expected, rtol=1e-12)


def test_measurement_date_and_subject(tmp_path):
    """Test the date of the acquisition (with its timezone) and the subject."""
    path, _ = _routine(tmp_path)
    raw = read_raw_dicom(path)
    tz = dt.timezone(dt.timedelta(hours=1))
    assert raw.info["meas_date"] == dt.datetime(2024, 3, 5, 10, 11, 12, 250000, tz)
    subject = raw.info["subject_info"]
    assert subject["his_id"] == "sub-01"
    assert subject["sex"] == FIFF.FIFFV_SUBJ_SEX_FEMALE
    assert subject["birthday"] == dt.date(1990, 1, 2)


@pytest.mark.parametrize(
    "date, timezone, expected",
    [
        ("20240305101112", None, dt.datetime(2024, 3, 5, 10, 11, 12, tzinfo=dt.UTC)),
        ("202403051011-0200", "+0100", dt.datetime(2024, 3, 5, 12, 11, tzinfo=dt.UTC)),
        ("2024", None, dt.datetime(2024, 1, 1, tzinfo=dt.UTC)),
    ],
)
def test_partial_dates_and_timezones(tmp_path, date, timezone, expected):
    """Test a date with its own offset, without timezone, or partial (PS3.5 6.2)."""
    path = _one_channel(
        tmp_path / "x.dcm",
        _channel("Cz"),
        AcquisitionDateTime=date,
        TimezoneOffsetFromUTC=timezone,
    )
    assert read_raw_dicom(path).info["meas_date"] == expected


def test_invalid_date(tmp_path):
    """Test an invalid date: ignored, with a warning."""
    with pytest.warns(UserWarning, match="Invalid value for VR DT"):  # pydicom
        path = _one_channel(
            tmp_path / "x.dcm", _channel("Cz"), AcquisitionDateTime="abcd"
        )
    with pytest.warns(RuntimeWarning, match="Invalid DICOM date time"):
        raw = read_raw_dicom(path)
    assert raw.info["meas_date"] is None


def test_annotations(tmp_path):
    """Test the annotations: positions, segments, channels, values of their group."""
    path, _ = _routine(tmp_path)
    annotations = read_raw_dicom(path).annotations
    assert list(annotations.description) == ["stim", "left", "artifact"]
    assert_allclose(annotations.onset, [0.4, 0.8, 2.0])
    assert_allclose(annotations.duration, [0.0, 0.4, 0.4])
    assert annotations.ch_names[0] == ()
    assert annotations.ch_names[2] == ("EOG left", "ECG")
    assert annotations.extras[0] == {}
    assert annotations.extras[1] == {"trial": 7}


def _value(group, name, value):
    """Return a Waveform Annotation Sequence item: a numeric value of a group."""
    item = _annotation(None, None, None, AnnotationGroupNumber=group)
    item.ConceptNameCodeSequence = [_code(name, "99LOCAL", name)]
    item.NumericValue = value
    return item


def test_annotation_group_values(tmp_path):
    """Test the values of a group: on its first annotation only, in any order."""
    annotations = [
        _value(1, "trial", 3),  # before its annotation
        _annotation("left", [11], "POINT", AnnotationGroupNumber=1),
        _annotation("left again", [21], "POINT", AnnotationGroupNumber=1),
        _value(1, "score", 0.5),
        _value(2, "orphan", 1),  # no annotation in group 2: ignored
    ]
    group = _group([_channel("Cz")], 10.0, _samples(1, 100))
    path = _write(tmp_path / "x.dcm", [group], annotations=annotations)
    extras = read_raw_dicom(path).annotations.extras
    assert extras == [{"trial": 3, "score": 0.5}, {}]


@pytest.mark.parametrize(
    "syntax",
    [ExplicitVRLittleEndian, ImplicitVRLittleEndian, DeflatedExplicitVRLittleEndian],
)
def test_transfer_syntaxes_and_file_like(tmp_path, syntax):
    """Test the transfer syntaxes, from a file and from a file-like object."""
    path, samples = _routine(tmp_path, syntax=syntax)
    raw = read_raw_dicom(path)
    assert_allclose(raw.get_data(picks=[0]), _physical(samples[:1]), rtol=1e-12)
    assert len(raw.annotations) == 3
    # the samples stay in the file in Explicit VR Little Endian only
    lazy = raw._raw_extras[0]["groups"][0].offset is not None
    assert lazy == (syntax == ExplicitVRLittleEndian)
    # e.g. the bytes of a file retrieved from a PACS: kept by the Raw, read lazily
    fid = io.BytesIO(path.read_bytes())
    from_bytes = _test_raw_reader(
        read_raw_dicom,
        fname=fid,
        test_preloading=False,  # as read_raw_fif: no file name to reopen
        test_kwargs=False,
    )
    assert from_bytes.filenames == (None,)
    assert from_bytes._raw_extras[0]["source"] is fid
    assert (from_bytes._raw_extras[0]["groups"][0].offset is not None) == lazy
    assert_array_equal(from_bytes.get_data(), raw.get_data())
    assert from_bytes.annotations == raw.annotations
    with path.open("rb") as fid:  # an open file: read from its path
        from_file = read_raw_dicom(fid)
    assert from_file.filenames == (path,)
    assert_array_equal(from_file.get_data(), raw.get_data())


@pytest.mark.parametrize("interpretation", ["SL", "SV", "US"])
def test_sample_formats(tmp_path, interpretation):
    """Test the sample formats of the Waveform module."""
    path, samples = _routine(tmp_path, interpretation=interpretation)
    raw = read_raw_dicom(path, preload=True)
    expected = samples[:1] % 65536 if interpretation == "US" else samples[:1]
    assert_allclose(raw.get_data(picks=[0]), _physical(expected), rtol=1e-12)


def test_several_groups_and_rates(tmp_path):
    """Test a Sleep EEG file with groups at the same rate and at a lower rate."""
    eeg = [_channel(f"E{i}") for i in range(64)]
    more = [_channel(f"E{i}") for i in range(64, 66)]
    temperature = [_channel("Temp", unit="Cel", sensitivity=0.01)]
    samples = _samples(67, 200)
    groups = [
        _group(eeg, 100.0, samples[:64]),
        _group(more, 100.0, samples[64:66]),
        _group(temperature, 1.0, samples[66:, :2]),
    ]
    note = _annotation("note", [2], "POINT", channels=(3, 1))
    path = _write(tmp_path / "psg.dcm", groups, annotations=[note], sop_class=SLEEP_EEG)
    raw = _test_raw_reader(read_raw_dicom, fname=path)
    assert raw.info["sfreq"] == 100.0 and len(raw.ch_names) == 67
    assert_allclose(raw.get_data(picks="eeg"), _physical(samples[:66]), rtol=1e-12)
    # the 1 Hz channel is upsampled as by read_raw_edf (the baseline in stored units)
    stored = samples[66:, :2] + BASELINE / (0.01 * CORRECTION)
    expected = resample(stored.astype(float), 200, 2, npad=0, axis=-1)
    expected *= 0.01 * CORRECTION
    assert_allclose(raw.get_data(picks="Temp"), expected, rtol=1e-12, atol=1e-12)
    # a position in the 1 Hz group, on its channel
    assert_allclose(raw.annotations.onset, [1.0])
    assert raw.annotations.ch_names[0] == ("Temp",)


@pytest.mark.parametrize("baseline", [0, BASELINE])
def test_read_segments(tmp_path, baseline):
    """Test reading segments and channels, with and without baselines."""
    channels = [_channel(f"E{i}") for i in range(3)]
    for channel in channels:
        channel.ChannelBaseline = baseline
    samples = _samples(3, 5000)
    path = _write(tmp_path / "x.dcm", [_group(channels, 1000.0, samples)])
    raw = read_raw_dicom(path)
    expected = (samples * 0.5 * CORRECTION + baseline) * 1e-6
    for start, stop in [
        (0, 5000),
        (1000, 1024),
        (1023, 1025),
        (17, 4099),
        (4096, 5000),
    ]:
        data = raw.get_data(start=start, stop=stop)
        assert_allclose(data, expected[:, start:stop], rtol=1e-12, atol=0)
    assert_allclose(raw.get_data(picks=[2, 0]), expected[[2, 0]], rtol=1e-12)


def test_undefined_lengths(tmp_path):
    """Test sequences of undefined length, inside and outside the Waveform Sequence."""
    channels = [_channel(f"E{i}") for i in range(3)]
    samples = _samples(3, 100)
    group = _group(channels, 100.0, samples)
    group["ChannelDefinitionSequence"].is_undefined_length = True
    path = _write(tmp_path / "x.dcm", [group])
    raw = read_raw_dicom(path)
    assert raw._raw_extras[0]["groups"][0].offset is not None  # still lazy
    assert_allclose(raw.get_data(), _physical(samples), rtol=1e-12)
    # a Waveform Sequence of undefined length: the whole file is decoded
    ds = pydicom.dcmread(path)
    ds["WaveformSequence"].is_undefined_length = True
    ds.save_as(path)
    raw = read_raw_dicom(path)
    assert raw._raw_extras[0]["groups"][0].offset is None
    assert_allclose(raw.get_data(), _physical(samples), rtol=1e-12)


def test_modalities_and_eog_sources(tmp_path):
    """Test the channel types of an EOG object, and a CID 3033 source."""
    channels = [
        _channel("E1", source=("7:1345", "MDC", "El6")),
        _channel("E2", source=("7:1370", "MDC", "Er5")),
    ]
    group = _group(channels, 200.0, _samples(2, 100))
    path = _write(
        tmp_path / "eog.dcm", [group], sop_class=ELECTROOCULOGRAM, modality="EOG"
    )
    assert read_raw_dicom(path).get_channel_types() == ["eog", "eog"]
    path = _write(tmp_path / "eeg.dcm", [group])  # EOG electrodes in an EEG object
    assert read_raw_dicom(path).get_channel_types() == ["eog", "eog"]


def test_annotation_ranges(tmp_path):
    """Test the temporal ranges of the annotations."""
    coded = _annotation(None, [51], "POINT")
    coded.ConceptNameCodeSequence = [_code("130835", "DCM", "Sleep Stage N2")]
    annotations = [
        _annotation("points", [11, 21], "MULTIPOINT"),
        _annotation("segments", [11, 20, 31, 40], "MULTISEGMENT"),
        _annotation("begin", [101], "BEGIN"),
        _annotation("end", [100], "END"),
        _annotation("all", None, None),
        _annotation("offsets", None, "SEGMENT", ReferencedTimeOffsets=[1, 1.5]),
        _annotation(
            "date", None, "POINT", ReferencedDateTime=["20240305101113.250000"]
        ),
        coded,
    ]
    group = _group([_channel("Cz")], 10.0, _samples(1, 400))
    path = _write(tmp_path / "x.dcm", [group], annotations=annotations)
    found = {
        (a["description"], round(a["onset"], 6), round(a["duration"], 6))
        for a in read_raw_dicom(path).annotations
    }
    assert found == {
        ("points", 1.0, 0.0),
        ("points", 2.0, 0.0),
        ("segments", 1.0, 1.0),
        ("segments", 3.0, 1.0),
        ("begin", 10.0, 30.0),
        ("end", 0.0, 10.0),
        ("all", 0.0, 40.0),
        ("offsets", 1.0, 0.5),
        ("date", 1.0, 0.0),
        ("Sleep Stage N2", 5.0, 0.0),
    }


@pytest.mark.parametrize(
    "unit, scale, ch_type",
    [
        ("mV", 1e-3, "eeg"),
        ("uV", 1e-6, "eeg"),
        ("µV", 1e-6, "eeg"),  # the micro sign instead of UCUM's u
        ("V", 1.0, "eeg"),
        ("%", 1.0, "misc"),  # not a voltage: cannot be an EEG channel
        (None, 1e-6, "eeg"),  # no units: read as µV, with a warning
    ],
)
def test_units(tmp_path, unit, scale, ch_type):
    """Test the units of the channels."""
    path = _one_channel(tmp_path / "x.dcm", _channel("Cz", unit=unit))
    if unit is None:
        with pytest.warns(RuntimeWarning, match="without units"):
            raw = read_raw_dicom(path)
    else:
        raw = read_raw_dicom(path)
    assert raw.get_channel_types() == [ch_type]
    expected_unit = FIFF.FIFF_UNIT_V if ch_type == "eeg" else FIFF.FIFF_UNIT_NONE
    assert raw.info["chs"][0]["unit"] == expected_unit
    expected = _physical(_samples(1, 100), unit=scale)
    assert_allclose(raw.get_data(), expected, rtol=1e-12)


def test_channel_names(tmp_path):
    """Test the Channel Label, else the meaning of the Channel Source."""
    channels = [_channel("Fpz-Cz"), _channel("", source=("7:1008", "MDC", "Fz"))]
    group = _group(channels, 100.0, _samples(2, 100))
    assert read_raw_dicom(_write(tmp_path / "x.dcm", [group])).ch_names == [
        "Fpz-Cz",
        "Fz",
    ]


def test_invalid_files(tmp_path):
    """Test the errors on files that are not DICOM EEG."""
    path = tmp_path / "x.dcm"
    path.write_bytes(b"not a DICOM file")
    with pytest.raises(ValueError, match="not a DICOM file"):
        read_raw_dicom(path)
    with pytest.raises(ValueError, match="file-like is not a DICOM file"):
        read_raw_dicom(io.BytesIO(b"not a DICOM file"))
    group = _group([_channel("I")], 500.0, _samples(1, 10))
    ecg = "1.2.840.10008.5.1.4.1.1.9.1.2"  # General ECG Waveform Storage
    _write(path, [group], sop_class=ecg, modality="ECG")
    with pytest.raises(ValueError, match="not a DICOM EEG file"):
        read_raw_dicom(path)
    group.WaveformBitsAllocated, group.WaveformSampleInterpretation = 8, "MB"
    _write(path, [group])
    with pytest.raises(ValueError, match="mu-law"):
        read_raw_dicom(path)


def test_read_raw(tmp_path):
    """Test the dispatch of .dcm files by read_raw."""
    path, _ = _routine(tmp_path)
    assert read_raw(path).ch_names == read_raw_dicom(path).ch_names


@testing.requires_testing_data
def test_testing_files():
    """Test the files of the testing dataset (written by other tools)."""
    raw = _test_raw_reader(read_raw_dicom, fname=routine_fname)
    assert raw.get_channel_types().count("eog") == 3 and len(raw.ch_names) == 25
    assert len(raw.annotations) > 0 and raw.info["sfreq"] == 250
    raw = _test_raw_reader(read_raw_dicom, fname=highdensity_fname)
    assert len(raw.ch_names) == 70
    raw = _test_raw_reader(read_raw_dicom, fname=psg_fname)
    assert len(set(raw.get_channel_types())) > 2
    # dicomwf 0.3.0: 64-bit samples, no units
    with pytest.warns(RuntimeWarning, match="without units"):
        raw = read_raw_dicom(dicomwf_fname)
    assert len(raw.ch_names) == 5
    assert isinstance(raw.annotations, Annotations)
    assert_array_equal(raw.get_data().shape, (5, raw.n_times))
