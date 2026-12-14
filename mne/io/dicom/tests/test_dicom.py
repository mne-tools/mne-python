# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import datetime as dt
import io
from collections import Counter
from contextlib import nullcontext

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mne._fiff.constants import FIFF
from mne.datasets import testing
from mne.io import read_raw_dicom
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
ROUTINE_SCALP_EEG = "1.2.840.10008.5.1.4.1.1.9.7.1"
DTYPES = {"SS": "<i2", "US": "<u2", "SL": "<i4"}


@testing.requires_testing_data
@pytest.mark.parametrize(
    "fname, ch_types, bads, n_annotations",
    [
        ("synthetic_routine_scalp_eeg.dcm", {"eeg": 22, "eog": 3}, [], 8),
        ("synthetic_highdensity_sleep_eeg.dcm", {"eeg": 70}, [], 1),
        (
            "synthetic_polysomnography_sleep_eeg.dcm",
            {"eeg": 2, "eog": 1, "emg": 1, "resp": 1, "temperature": 1},
            ["EMG submental"],
            4,
        ),
        ("dicomwf_0.3.0.dcm", {"eeg": 5}, [], 0),  # 64-bit samples, no units
    ],
)
def test_testing_files(fname, ch_types, bads, n_annotations):
    """Test the files of the testing dataset (written by other tools)."""
    no_units = fname.startswith("dicomwf")
    with (
        pytest.warns(RuntimeWarning, match="without units")
        if no_units
        else nullcontext()
    ):
        raw = _test_raw_reader(read_raw_dicom, fname=data_dir / fname)
    assert Counter(raw.get_channel_types()) == ch_types
    assert raw.info["bads"] == bads
    assert len(raw.annotations) == n_annotations
    if fname.startswith("synthetic_routine"):  # values of their Annotation Group
        assert sum(bool(extras) for extras in raw.annotations.extras) == 7


# The files below are built with pydicom alone, for what the testing files lack.


def _code(value, scheme, meaning):
    """Return a code sequence item."""
    item = Dataset()
    item.CodeValue, item.CodingSchemeDesignator, item.CodeMeaning = (
        value,
        scheme,
        meaning,
    )
    return item


def _channel(label, unit="uV", source=None, modifier=None):
    """Return a Channel Definition Sequence item: sensitivity 0.5 × 2, baseline 10."""
    channel = Dataset()
    channel.ChannelLabel = label
    channel.ChannelSourceSequence = [_code(*(source or ("99X", "99LOCAL", label)))]
    if modifier is not None:
        channel.ChannelSourceModifiersSequence = [_code(*modifier)]
    channel.ChannelSensitivityUnitsSequence = [_code(unit, "UCUM", unit)]
    channel.ChannelSensitivity = 0.5
    channel.ChannelSensitivityCorrectionFactor = 2
    channel.ChannelBaseline = 10
    channel.FilterLowFrequency, channel.FilterHighFrequency = 0.5, 70
    return channel


def _physical(samples, scale=1e-6):
    """Return the physical values of samples of channels made by _channel."""
    return (samples * 0.5 * 2 + 10) * scale


def _samples(n_channels, n_samples, low=-1000):
    """Return random integer samples, (n_channels, n_samples)."""
    return np.random.default_rng(0).integers(low, 1000, (n_channels, n_samples))


def _annotation(text, range_type, channels=(1, 0), **elements):
    """Return a Waveform Annotation Sequence item (channels: (group, channel)...)."""
    item = Dataset()
    if text is not None:
        item.UnformattedTextValue = text
    item.ReferencedWaveformChannels = list(channels)
    if range_type is not None:
        item.TemporalRangeType = range_type
    for keyword, value in elements.items():
        setattr(item, keyword, value)
    return item


def _write(
    path,
    channels,
    samples,
    *,
    sfreq=100.0,
    interpretation="SS",
    syntax=ExplicitVRLittleEndian,
    sop_class=ROUTINE_SCALP_EEG,
    **elements,
):
    """Write a file of one multiplex group: ``samples`` is (n_channels, n_samples)."""
    group = Dataset()
    group.NumberOfWaveformChannels, group.NumberOfWaveformSamples = samples.shape
    group.SamplingFrequency = sfreq
    group.ChannelDefinitionSequence = channels
    dtype = np.dtype(DTYPES.get(interpretation, "u1"))
    group.WaveformBitsAllocated = dtype.itemsize * 8
    group.WaveformSampleInterpretation = interpretation
    group.WaveformData = samples.T.astype(dtype).tobytes()
    ds = Dataset()
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, generate_uid()
    ds.Modality = "EEG"
    ds.WaveformSequence = [group]
    for keyword, value in elements.items():
        setattr(ds, keyword, value)
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = syntax
    ds.save_as(path, enforce_file_format=True)
    return path


def test_read_raw_dicom(tmp_path):
    """Test units, channel types and names, dates, subject and annotation ranges."""
    channels = [
        _channel("Fz"),
        _channel("", source=("7:1016", "MDC", "Cz")),  # named after its source
        _channel("E1", "mV", source=("7:1345", "MDC", "El6")),  # EOG lead (CID 3033)
        _channel("ECG", unit="V", modifier=("ECG", "DCM", "Electrocardiography")),
    ]
    channels[2].ChannelStatus = "QUESTIONABLE"
    coded = _annotation(None, "POINT", ReferencedSamplePositions=[501])
    coded.ConceptNameCodeSequence = [_code("130835", "DCM", "Sleep Stage N2")]
    annotations = [
        _annotation("points", "MULTIPOINT", ReferencedSamplePositions=[101, 201]),
        _annotation(
            "segments", "MULTISEGMENT", ReferencedSamplePositions=[101, 200, 301, 400]
        ),
        _annotation("begin", "BEGIN", ReferencedSamplePositions=[1001]),
        _annotation("end", "END", ReferencedSamplePositions=[1000]),
        _annotation("all", None),  # no position: the whole recording
        _annotation("offsets", "SEGMENT", ReferencedTimeOffsets=[1, 1.5]),
        # a date time without offset is in the timezone of the acquisition
        _annotation("date", "POINT", ReferencedDateTime=["20240305101113.25"]),
        _annotation(
            "artifact", None, (1, 2, 1, 4), ReferencedSamplePositions=[501, 600]
        ),
        coded,
    ]
    samples = _samples(4, 4000)
    path = _write(
        tmp_path / "x.dcm",
        channels,
        samples,
        WaveformAnnotationSequence=annotations,
        AcquisitionDateTime="20240305101112.25-0200",  # its offset over the one below
        TimezoneOffsetFromUTC="+0100",
        PatientID="sub-01",
        PatientSex="F",
        PatientBirthDate="19900102",
    )
    raw = _test_raw_reader(read_raw_dicom, fname=path)
    assert raw.ch_names == ["Fz", "Cz", "E1", "ECG"]
    assert raw.get_channel_types() == ["eeg", "eeg", "eog", "ecg"]
    assert raw.info["bads"] == ["E1"]
    assert raw.info["highpass"] == 0.5 and raw.info["lowpass"] == 50  # Nyquist
    scales = np.array([[1e-6], [1e-6], [1e-3], [1.0]])
    assert_allclose(raw.get_data(), _physical(samples, scales), rtol=1e-12)
    assert raw.info["meas_date"] == dt.datetime(2024, 3, 5, 12, 11, 12, 250000, dt.UTC)
    subject = raw.info["subject_info"]
    assert subject["sex"] == FIFF.FIFFV_SUBJ_SEX_FEMALE
    assert subject["birthday"] == dt.date(1990, 1, 2)
    found = {
        (a["description"], round(a["onset"], 6), round(a["duration"], 6), a["ch_names"])
        for a in raw.annotations
    }
    assert found == {
        ("points", 1.0, 0.0, ()),
        ("points", 2.0, 0.0, ()),
        ("segments", 1.0, 1.0, ()),
        ("segments", 3.0, 1.0, ()),
        ("begin", 10.0, 30.0, ()),
        ("end", 0.0, 10.0, ()),
        ("all", 0.0, 40.0, ()),
        ("offsets", 1.0, 0.5, ()),
        ("date", 1.0, 0.0, ()),
        ("artifact", 5.0, 1.0, ("Cz", "ECG")),
        ("Sleep Stage N2", 5.0, 0.0, ()),
    }


@pytest.mark.parametrize(
    "syntax, interpretation",
    [
        (ImplicitVRLittleEndian, "SS"),
        (DeflatedExplicitVRLittleEndian, "SS"),
        (ExplicitVRLittleEndian, "US"),
        (ExplicitVRLittleEndian, "SL"),
    ],
)
def test_transfer_syntaxes_and_formats(tmp_path, syntax, interpretation):
    """Test transfer syntaxes and sample formats, from a path, a file or bytes."""
    samples = _samples(2, 400, low=0 if interpretation == "US" else -1000)
    channels = [_channel("A"), _channel("B")]
    path = _write(
        tmp_path / "x.dcm",
        channels,
        samples,
        interpretation=interpretation,
        syntax=syntax,
    )
    raw = read_raw_dicom(path)
    assert_allclose(raw.get_data(), _physical(samples), rtol=1e-12)
    # the samples stay in the file in Explicit VR Little Endian only
    lazy = raw._raw_extras[0]["groups"][0].offset is not None
    assert lazy == (syntax == ExplicitVRLittleEndian)
    with path.open("rb") as fid:  # an open file: read from its path
        assert read_raw_dicom(fid).filenames == (path,)
    # e.g. the bytes of a file retrieved from a PACS: kept by the Raw
    from_bytes = _test_raw_reader(
        read_raw_dicom,
        fname=io.BytesIO(path.read_bytes()),
        test_preloading=False,  # as read_raw_fif: no file name to reopen
        test_kwargs=False,
    )
    assert from_bytes.filenames == (None,)
    assert_array_equal(from_bytes.get_data(), raw.get_data())


def test_undefined_lengths(tmp_path):
    """Test sequences of undefined length, inside and outside the Waveform Sequence."""
    samples = _samples(2, 100)
    path = _write(tmp_path / "x.dcm", [_channel("A"), _channel("B")], samples)
    ds = pydicom.dcmread(path)
    ds.WaveformSequence[0]["ChannelDefinitionSequence"].is_undefined_length = True
    ds.save_as(path)
    assert read_raw_dicom(path)._raw_extras[0]["groups"][0].offset is not None
    ds["WaveformSequence"].is_undefined_length = True  # the whole file is decoded
    ds.save_as(path)
    raw = read_raw_dicom(path)
    assert raw._raw_extras[0]["groups"][0].offset is None
    assert_allclose(raw.get_data(), _physical(samples), rtol=1e-12)


def test_invalid_files(tmp_path):
    """Test the errors and warnings on invalid files."""
    path = tmp_path / "x.dcm"
    path.write_bytes(b"not a DICOM file")
    with pytest.raises(ValueError, match="not a DICOM file"):
        read_raw_dicom(path)
    channels, samples = [_channel("I")], _samples(1, 10)
    ecg = "1.2.840.10008.5.1.4.1.1.9.1.2"  # General ECG Waveform Storage
    _write(path, channels, samples, sop_class=ecg)
    with pytest.raises(ValueError, match="not a DICOM EEG file"):
        read_raw_dicom(path)
    _write(path, channels, samples, interpretation="MB")
    with pytest.raises(ValueError, match="mu-law"):
        read_raw_dicom(path)
    with pytest.warns(UserWarning, match="Invalid value for VR DT"):  # pydicom
        _write(path, channels, samples, AcquisitionDateTime="abcd")
    with pytest.warns(RuntimeWarning, match="Invalid DICOM date time"):
        raw = read_raw_dicom(path)
    assert raw.info["meas_date"] is None
