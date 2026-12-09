# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

"""Read DICOM EEG files (the neurophysiology waveforms of DICOM Supplement 217).

A DICOM waveform file holds a single dataset. The parts read here, and where:

- the Patient and Acquisition attributes → :func:`_create_info`;
- the Waveform Sequence, with one item per multiplex group (channels sampled together,
  at one rate) → :func:`_read_dataset`, :func:`_parse_group`:

  - its Channel Definition Sequence, one item per channel → :func:`_parse_channel`;
  - its Waveform Data, the integer samples, interleaved (the first sample of every
    channel, then the second...) → :func:`_read_samples`;

- the Waveform Annotation Sequence → :func:`_read_annotations`.

References: PS3.3 A.34 (the EEG, EMG, EOG and respiratory objects), C.10.9 (Waveform
module) and C.10.10 (Waveform Annotation module); PS3.5 (encoding); PS3.16 (codes).
"""

import contextlib
import datetime as dt
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mne._fiff.constants import FIFF
from mne._fiff.meas_info import _unique_channel_names, create_info
from mne._fiff.utils import _mult_cal_one
from mne.annotations import Annotations
from mne.filter import resample
from mne.io.base import BaseRaw, _get_fname_rep
from mne.io.fiff.raw import _path_from_fname
from mne.utils import (
    _check_fname,
    _file_like,
    _soft_import,
    _verbose_control,
    fill_doc_static,
    logger,
    verbose_static,
    warn,
)
from mne.utils._typing import FileLike

# PS3.4 Annex B: the SOP Classes read here
_SOP_CLASSES = {
    "1.2.840.10008.5.1.4.1.1.9.7.1": "Routine Scalp Electroencephalogram",
    "1.2.840.10008.5.1.4.1.1.9.7.2": "Electromyogram",
    "1.2.840.10008.5.1.4.1.1.9.7.3": "Electrooculogram",
    "1.2.840.10008.5.1.4.1.1.9.7.4": "Sleep Electroencephalogram",
    "1.2.840.10008.5.1.4.1.1.9.6.2": "Multi-channel Respiratory Waveform",
}
# The MNE channel type of a Modality (PS3.3 A.34), or of a code of PS3.16 CID 34
# "Waveform Acquisition Modality" (scheme DCM) given as a Channel Source Modifier
_MODALITY_TYPES = {
    "EEG": "eeg",
    "EOG": "eog",
    "EMG": "emg",
    "ECG": "ecg",
    "RESP": "resp",
}
# PS3.16 CID 3033 "EOG Lead" (scheme MDC): the Channel Sources that are EOG electrodes
# (E0, El1 to El7, Er1 to Er7, ElL, ErL, Ela, Elb, Era, Erb)
_EOG_LEADS = frozenset(
    ["7:1320", "7:1325", "7:1329", "7:1333", "7:1337", "7:1341", "7:1345", "7:1349"]
    + ["7:1354", "7:1358", "7:1362", "7:1366", "7:1370", "7:1374", "7:1378"]
    + ["7:1381", "7:1386", "7:1389", "7:1393", "7:1398", "7:1402"]
)
# The channel types measured in volts
_ELECTRICAL_TYPES = frozenset({"eeg", "eog", "emg", "ecg"})
# PS3.3 C.10.9.1.5: (Waveform Bits Allocated, Waveform Sample Interpretation) → dtype
_DTYPES = {
    (8, "SB"): "i1",
    (8, "UB"): "u1",
    (16, "SS"): "<i2",
    (16, "US"): "<u2",
    (32, "SL"): "<i4",
    (32, "UL"): "<u4",
    (64, "SV"): "<i8",
    (64, "UV"): "<u8",
}
# The UCUM codes of the voltages (Channel Sensitivity Units Sequence), in volts
_VOLTS = {"V": 1.0, "mV": 1e-3, "uV": 1e-6, "nV": 1e-9}
# PS3.3 C.10.9.1.4.2: the Channel Status values of a bad channel
_BAD_STATUSES = frozenset({"QUESTIONABLE", "INVALID", "DISCONNECTED"})
_SEXES = {"M": FIFF.FIFFV_SUBJ_SEX_MALE, "F": FIFF.FIFFV_SUBJ_SEX_FEMALE}

# PS3.5 encoding: a tag is (group << 16) | element
_WAVEFORM_SEQUENCE_TAG = 0x54000100
_WAVEFORM_DATA_TAG = 0x54001010
_ITEM_TAG = 0xFFFEE000
_UNDEFINED_LENGTH = 0xFFFFFFFF


@verbose_static("preload")
def read_raw_dicom(
    fname: Path | str | FileLike,
    *,
    preload: bool | str = False,
    verbose: bool | str | int | None = None,
) -> "RawDICOM":
    """Read a DICOM EEG file (neurophysiology waveform of DICOM Supplement 217).

    Reads the Routine Scalp EEG, Sleep EEG, Electromyogram, Electrooculogram and
    Multi-channel Respiratory Waveform objects. Reading requires ``pydicom``.

    Parameters
    ----------
    fname : path-like | file-like
        Path to the DICOM file, or a file-like object (e.g. the bytes of a file
        retrieved from a PACS), which the Raw keeps to read its samples.
    preload : bool | str
        Preload data into memory for data manipulation and faster indexing.
        If True, the data will be preloaded into memory (fast, requires
        large amount of memory). If preload is a string, it is the name of a
        freshly created memory-mapped file used to store the data on the hard
        drive (slower, requires less memory). An existing file is overwritten.
        The caller owns the file and is responsible for removing it after the
        Raw object is no longer in use. For supported Raw readers, the exact string
        ``"auto"`` instead reuses decoded data below the directory configured by
        :func:`mne.set_cache_dir`. Entries persist without a size limit and are mapped
        copy-on-write. Use ``Path("auto")`` for a literal filename.

        .. versionchanged:: 1.13
           Support for the ``"auto"`` decoded-data cache was added.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    Returns
    -------
    raw : instance of RawDICOM
        A Raw object containing DICOM data.
        See :class:`mne.io.Raw` for documentation of attributes and methods.

    See Also
    --------
    mne.io.Raw : Documentation of attributes and methods of RawDICOM.

    Notes
    -----
    A DICOM waveform stores integer samples, in one or several multiplex groups. The
    channels of all the groups are read, scaled by their Channel Sensitivity, Channel
    Sensitivity Correction Factor and Channel Baseline, in volts for the electrical
    channels. When the groups have different sampling rates (e.g. a polysomnography),
    the channels sampled at a lower rate are upsampled to the highest one, as
    :func:`mne.io.read_raw_edf` does. The samples are read on demand (``preload=False``)
    unless the transfer syntax requires decoding the whole file (e.g. Deflate).

    The channel types come from the Modality of the object (EEG, EOG, EMG, RESP) or,
    for the other channels of an EEG object, from a Channel Source Modifier of CID 34
    (e.g. ``EOG``, ``ECG``) or a Channel Source of CID 3033 (EOG electrode). Channels in
    a unit that is not a voltage are ``temperature`` (degree Celsius) or ``misc``
    channels. The channels with a Channel Status ``QUESTIONABLE``, ``INVALID`` or
    ``DISCONNECTED`` are marked as bad.

    The Waveform Annotation Sequence gives the annotations, at their sample positions,
    time offsets or date times, with their Temporal Range Type (point, segment, several,
    begin, end). An annotation that refers to some channels only gets their
    ``ch_names``. The values attached to an annotation by an Annotation Group Number
    (Numeric Value or Concept Code Sequence) are stored in its ``extras``.

    Each object of a recording is a separate file (e.g. the EEG and the EMG of a
    polysomnography): read them one at a time. The positions of the electrodes are not
    stored in these objects (only the codes of the EEG leads); a standard montage can be
    set with :meth:`mne.io.Raw.set_montage`. DICOM Waveform Annotation Structured
    Reports (separate files) are not read.

    .. versionadded:: 1.14
    """
    return RawDICOM(fname, preload=preload, verbose=verbose)


@fill_doc_static("preload", "verbose")
class RawDICOM(BaseRaw):
    """Raw object from a DICOM EEG file.

    Parameters
    ----------
    fname : path-like | file-like
        Path to the DICOM file, or a file-like object (e.g. the bytes of a file
        retrieved from a PACS), which the Raw keeps to read its samples.
    preload : bool | str
        Preload data into memory for data manipulation and faster indexing.
        If True, the data will be preloaded into memory (fast, requires
        large amount of memory). If preload is a string, it is the name of a
        freshly created memory-mapped file used to store the data on the hard
        drive (slower, requires less memory). An existing file is overwritten.
        The caller owns the file and is responsible for removing it after the
        Raw object is no longer in use. For supported Raw readers, the exact string
        ``"auto"`` instead reuses decoded data below the directory configured by
        :func:`mne.set_cache_dir`. Entries persist without a size limit and are mapped
        copy-on-write. Use ``Path("auto")`` for a literal filename.

        .. versionchanged:: 1.13
           Support for the ``"auto"`` decoded-data cache was added.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    See Also
    --------
    mne.io.Raw : Documentation of attributes and methods.
    mne.io.read_raw_dicom : Recommended way to read DICOM EEG files.
    """

    @_verbose_control
    def __init__(self, fname, *, preload=False, verbose=None):
        _soft_import("pydicom", "reading DICOM EEG files", strict=True)
        if not _file_like(fname):
            fname = _check_fname(fname, "read", True, "fname")
        ds, groups = _read_dataset(fname)
        sfreq, n_times = _check_groups(groups, _get_fname_rep(fname))
        # the samples are read from the file (reopened), else from the file-like object
        path = _path_from_fname(fname)
        source = path if path is not None and path.is_file() else fname
        channels = [channel for group in groups for channel in group.channels]
        acquisition = _parse_datetime(ds.get("AcquisitionDateTime"), _timezone(ds))
        info = _create_info(ds, groups, channels, sfreq, acquisition)

        raw_extras = dict(
            source=source,
            groups=groups,
            sfreq=sfreq,
            n_times=n_times,
            baselines=np.array([channel.baseline for channel in channels]),
            upsampled={},  # the low-rate groups once upsampled, by their first channel
        )
        two_bytes = all(group.dtype.itemsize == 2 for group in groups)
        super().__init__(
            info,
            preload,
            filenames=[path],
            last_samps=[n_times - 1],
            raw_extras=[raw_extras],
            orig_format="short" if two_bytes else "int",
            verbose=verbose,
        )
        annotations = _read_annotations(
            ds, groups, self.ch_names, n_times / sfreq, acquisition, info["meas_date"]
        )
        if annotations is not None:
            self.set_annotations(annotations, emit_warning=False)

    def _read_segment_file(self, data, idx, fi, start, stop, cals, mult):
        """Read a chunk of raw data."""
        extras = self._raw_extras[fi]
        block = np.empty((len(extras["baselines"]), stop - start))
        for group in extras["groups"]:
            rows = slice(group.first, group.first + group.n_channels)
            baselines = extras["baselines"][rows, np.newaxis]
            if group.sfreq == extras["sfreq"]:
                samples = _read_samples(extras["source"], group, start, stop)
                np.add(samples.T, baselines, out=block[rows])
            else:
                # resampling needs whole channels: they are upsampled once, when first
                # read, and kept
                upsampled = extras["upsampled"]
                if group.first not in upsampled:
                    upsampled[group.first] = _upsample(
                        extras["source"], group, extras["n_times"]
                    )
                block[rows] = upsampled[group.first][:, start:stop] + baselines
        _mult_cal_one(data, block, idx, cals, mult)


@dataclass(frozen=True)
class _Channel:
    """A channel: an item of the Channel Definition Sequence (PS3.3 C.10.9.1)."""

    name: str
    type: str  # MNE channel type
    unit: str | None  # UCUM code of the Channel Sensitivity Units Sequence, if any
    fiff_unit: int
    cal: float  # the physical value of one stored unit, in SI units (V, °C...)
    baseline: float  # the Channel Baseline, in stored units
    highpass: float | None  # Filter Low Frequency (Hz)
    lowpass: float | None  # Filter High Frequency (Hz)
    bad: bool


@dataclass(frozen=True)
class _Group:
    """A multiplex group: an item of the Waveform Sequence (PS3.3 C.10.9.1).

    Its samples are either read from the file, at ``offset``, or kept in ``data``
    (when the whole file had to be decoded): exactly one of the two is set.
    """

    sfreq: float
    n_samples: int
    dtype: np.dtype
    channels: tuple[_Channel, ...]
    first: int  # the index of its first channel in the Raw
    line_freq: float | None
    offset: int | None
    data: bytes | None = field(default=None, repr=False)

    @property
    def n_channels(self):
        return len(self.channels)


# --- Samples --------------------------------------------------------------------------


def _read_samples(source, group, start, stop):
    """Read the stored samples ``start:stop`` of a group, as (n_samples, n_channels).

    ``source`` is the path of the file, or a file-like object.
    """
    if group.data is not None:
        values = np.frombuffer(
            group.data, group.dtype, group.n_samples * group.n_channels
        )
        return values.reshape(-1, group.n_channels)[start:stop]
    row_size = group.n_channels * group.dtype.itemsize
    with _open(source) as fid:
        fid.seek(group.offset + start * row_size)
        data = fid.read((stop - start) * row_size)
    return np.frombuffer(data, group.dtype).reshape(stop - start, group.n_channels)


def _upsample(fname, group, n_times):
    """Return the stored channels of a low-rate group, upsampled to ``n_times``.

    As :func:`mne.io.read_raw_edf` does: whole channels, without padding.
    """
    stored = _read_samples(fname, group, 0, group.n_samples).T.astype(np.float64)
    return resample(stored, n_times, group.n_samples, npad=0, axis=-1, verbose=False)


# --- Dataset and multiplex groups -----------------------------------------------------


def _read_dataset(fname):
    """Read the dataset and its multiplex groups, if possible without their samples.

    pydicom reads the dataset up to the Waveform Sequence. In Explicit VR Little Endian
    (the usual transfer syntax), the items of the sequence are then read without their
    samples, of which only the position in the file is kept (see
    :func:`_locate_waveform_data`). Otherwise (Implicit VR, Deflate), pydicom decodes
    the whole file and the samples are kept in memory.
    """
    import pydicom
    from pydicom.charset import convert_encodings
    from pydicom.errors import InvalidDicomError
    from pydicom.filereader import read_partial
    from pydicom.uid import ExplicitVRLittleEndian

    name = _get_fname_rep(fname)
    items = None  # [(Waveform Sequence item, position of its samples or None)]
    with _open(fname) as fid:
        try:
            ds = read_partial(
                fid, stop_when=lambda tag, *_: tag == _WAVEFORM_SEQUENCE_TAG
            )
        except InvalidDicomError as exc:
            raise ValueError(f"{name} is not a DICOM file ({exc})") from None
        _check_sop_class(ds, name)
        syntax = ds.file_meta.get("TransferSyntaxUID")
        if syntax is not None and not syntax.is_little_endian:
            raise ValueError(f"Big endian DICOM files are not supported ({name})")
        if syntax == ExplicitVRLittleEndian:
            encodings = convert_encodings(ds.get("SpecificCharacterSet"))
            items = _locate_waveform_data(fid, encodings)
        if items is None:
            logger.debug("Waveform Data not located: decoding the whole file")
            fid.seek(0)
            ds = pydicom.dcmread(fid)
            items = [(item, None) for item in ds.get("WaveformSequence") or []]

    default_type = _MODALITY_TYPES.get(str(ds.get("Modality", "")), "eeg")
    groups, first = [], 0
    for item, offset in items:
        groups.append(_parse_group(item, first, offset, default_type))
        first += groups[-1].n_channels
    return ds, groups


def _open(source):
    """Open a file, or rewind a file-like object (which is then left open)."""
    if _file_like(source):
        source.seek(0)
        return contextlib.nullcontext(source)
    return open(source, "rb")


def _check_sop_class(ds, name):
    """Raise an error if the dataset is not one of the objects read here."""
    sop_class = str(ds.get("SOPClassUID", ""))
    if sop_class not in _SOP_CLASSES:
        raise ValueError(
            f"{name} is not a DICOM EEG file: its SOP Class ({sop_class or 'missing'}) "
            "is not one of the neurophysiology waveforms (Routine Scalp EEG, Sleep "
            "EEG, Electromyogram, Electrooculogram, Multi-channel Respiratory Waveform)"
        )


def _locate_waveform_data(fid, encodings):
    """Read the items of the Waveform Sequence, without their samples.

    pydicom cannot skip the samples by itself: it reads every value of a sequence, even
    a large one. ``fid`` is just after the dataset read by pydicom, at the Waveform
    Sequence of an Explicit VR Little Endian file, encoded as (PS3.5 7.1.2, 7.5)::

        5400,0100 | "SQ" | 0000 | length              the Waveform Sequence
          FFFE,E000 | length                          an item (a multiplex group)
            ...                                       its elements, read by pydicom
            5400,1010 | "OB"/"OW" | 0000 | length     its Waveform Data
            samples                                   skipped, their position kept
          FFFE,E000 | length                          the next item...

    Only these headers are read here; pydicom reads the elements of each item, and
    stops at its Waveform Data. Returns ``[(item, position of its samples)]``, or
    ``None`` if a length is undefined or an item has no Waveform Data: the whole file
    then has to be decoded.
    """
    from pydicom.filereader import read_dataset

    tag, length = _read_header(fid, explicit_vr=True)
    if tag != _WAVEFORM_SEQUENCE_TAG or length == _UNDEFINED_LENGTH:
        return None
    items, sequence_end = [], fid.tell() + length
    while fid.tell() < sequence_end:
        tag, length = _read_header(fid, explicit_vr=False)
        if tag != _ITEM_TAG or length == _UNDEFINED_LENGTH:
            return None
        item_end = fid.tell() + length
        item = read_dataset(
            fid,
            is_implicit_VR=False,
            is_little_endian=True,
            bytelength=length,
            stop_when=lambda tag, *_: tag == _WAVEFORM_DATA_TAG,
            parent_encoding=encodings,
        )
        tag, _ = _read_header(fid, explicit_vr=True)  # where pydicom stopped
        if tag != _WAVEFORM_DATA_TAG:
            return None
        items.append((item, fid.tell()))
        fid.seek(item_end)
    return items


def _read_header(fid, explicit_vr):
    """Read the tag and the 4-byte value length of an item or of an element.

    An item header is a tag and a length; the header of an explicit VR element whose
    length takes 4 bytes (e.g. SQ, OB, OW) has its VR and 2 reserved bytes in between.
    Returns ``(None, None)`` at the end of the file.
    """
    header = struct.Struct("<HH4xI" if explicit_vr else "<HHI")
    data = fid.read(header.size)
    if len(data) < header.size:
        return None, None
    group, element, length = header.unpack(data)
    return (group << 16) | element, length


def _check_groups(groups, name):
    """Return the sampling rate and the number of samples of the Raw.

    They are those of the groups with the highest rate (the others are upsampled).
    """
    if not groups:
        raise ValueError(f"{name} has no waveform (its Waveform Sequence is empty)")
    sfreq = max(group.sfreq for group in groups)
    n_samples = {group.n_samples for group in groups if group.sfreq == sfreq}
    if len(n_samples) > 1:
        raise ValueError(
            f"The multiplex groups sampled at {sfreq} Hz have different "
            f"numbers of samples ({', '.join(map(str, sorted(n_samples)))})"
        )
    return sfreq, n_samples.pop()


def _parse_group(item, first, offset, default_type):
    """Return the multiplex group of an item; its samples are at ``offset`` if given."""
    key = (int(item.WaveformBitsAllocated), str(item.WaveformSampleInterpretation))
    if key not in _DTYPES:
        raise ValueError(
            f"Unsupported samples: {key[0]} bits {key[1]} (mu-law and A-law are not "
            "supported)"
        )
    definitions = list(item.get("ChannelDefinitionSequence") or [])
    n_channels = int(item.NumberOfWaveformChannels)
    if len(definitions) != n_channels:
        raise ValueError(
            f"{len(definitions)} channel definitions for {n_channels} waveform channels"
        )
    line_freq = item.get("PowerlineFrequency")
    return _Group(
        sfreq=float(item.SamplingFrequency),
        n_samples=int(item.NumberOfWaveformSamples),
        dtype=np.dtype(_DTYPES[key]),
        channels=tuple(
            _parse_channel(definition, default_type, first + index)
            for index, definition in enumerate(definitions)
        ),
        first=first,
        line_freq=float(line_freq) if line_freq else None,
        offset=offset,
        data=bytes(item.WaveformData) if offset is None else None,
    )


# --- Channels -------------------------------------------------------------------------


def _parse_channel(item, default_type, index):
    """Return the channel of an item of the Channel Definition Sequence."""
    source = _first_item(item, "ChannelSourceSequence")
    unit, scale, fiff_unit = _channel_unit(item)
    # physical value = stored value × sensitivity × correction factor + baseline
    sensitivity = float(item.get("ChannelSensitivity") or 1.0)
    sensitivity *= float(item.get("ChannelSensitivityCorrectionFactor") or 1.0)
    baseline = float(item.get("ChannelBaseline") or 0.0)
    highpass, lowpass = item.get("FilterLowFrequency"), item.get("FilterHighFrequency")
    statuses = _as_list(item.get("ChannelStatus") or [])
    return _Channel(
        name=_channel_name(item, source, index),
        type=_channel_type(item, source, default_type, unit, fiff_unit),
        unit=unit,
        fiff_unit=fiff_unit,
        cal=sensitivity * scale,
        baseline=baseline / sensitivity,
        highpass=float(highpass) if highpass else None,
        lowpass=float(lowpass) if lowpass else None,
        bad=any(str(status).strip() in _BAD_STATUSES for status in statuses),
    )


def _channel_name(item, source, index):
    """Return the Channel Label, else the meaning of the Channel Source."""
    name = str(item.get("ChannelLabel", "") or "").strip()
    if not name and source is not None:
        name = str(source.get("CodeMeaning", "") or "").strip()
    return name or f"CH{index + 1}"


def _channel_type(item, source, default_type, unit, fiff_unit):
    """Return the MNE type of a channel.

    It is the type of the object (its Modality), unless a Channel Source Modifier of
    CID 34 gives another one, or the Channel Source is an EOG electrode (CID 3033). A
    channel whose unit is not a voltage cannot be an electrical channel: it is then a
    ``temperature`` (``Cel``) or a ``misc`` channel.
    """
    ch_type = default_type
    for modifier in item.get("ChannelSourceModifiersSequence") or []:
        if modifier.get("CodingSchemeDesignator") == "DCM":
            ch_type = _MODALITY_TYPES.get(str(modifier.get("CodeValue", "")), ch_type)
    if ch_type == "eeg" and _is_eog_lead(source):
        ch_type = "eog"
    if fiff_unit != FIFF.FIFF_UNIT_V and ch_type in _ELECTRICAL_TYPES:
        ch_type = "temperature" if unit == "Cel" else "misc"
    return ch_type


def _is_eog_lead(source):
    """Return whether a Channel Source is an EOG electrode (CID 3033)."""
    return (
        source is not None
        and source.get("CodingSchemeDesignator") == "MDC"
        and str(source.get("CodeValue", "")) in _EOG_LEADS
    )


def _channel_unit(item):
    """Return the UCUM unit of a channel, its factor to SI units and its FIFF unit.

    Voltages are converted to volts. A channel without units is assumed to be in µV
    (the usual unit of EEG; :func:`_warn_missing_units` warns about it). Other units
    (e.g. ``Cel``) are kept as they are.
    """
    code = _first_item(item, "ChannelSensitivityUnitsSequence")
    unit = str(code.get("CodeValue", "")).strip() if code is not None else ""
    unit = unit.replace("µ", "u").replace("μ", "u")  # not UCUM, but frequent
    if not unit:
        return None, 1e-6, FIFF.FIFF_UNIT_V
    if unit in _VOLTS:
        return unit, _VOLTS[unit], FIFF.FIFF_UNIT_V
    return unit, 1.0, FIFF.FIFF_UNIT_CEL if unit == "Cel" else FIFF.FIFF_UNIT_NONE


# --- Measurement info -----------------------------------------------------------------


def _create_info(ds, groups, channels, sfreq, acquisition):
    """Create the measurement info."""
    _warn_missing_units(channels)
    ch_names = _unique_channel_names([channel.name for channel in channels])
    info = create_info(ch_names, sfreq, [channel.type for channel in channels])
    for channel, info_ch in zip(channels, info["chs"]):
        info_ch["cal"] = channel.cal
        info_ch["range"] = 1.0
        info_ch["unit"] = channel.fiff_unit
    with info._unlock():
        _set_filters(info, channels)
        line_freqs = [group.line_freq for group in groups if group.line_freq]
        if line_freqs:
            info["line_freq"] = line_freqs[0]
        subject_info = _subject_info(ds)
        if subject_info:
            info["subject_info"] = subject_info
    info["bads"] = [name for name, ch in zip(ch_names, channels) if ch.bad]
    if acquisition is not None:
        info.set_meas_date(acquisition)
    return info


def _warn_missing_units(channels):
    """Warn about the channels without units (read as µV)."""
    names = [channel.name for channel in channels if channel.unit is None]
    if names:
        warn(
            f"{len(names)} channel(s) without units (Channel Sensitivity Units "
            f"Sequence), assumed to be in µV: {', '.join(names[:5])}"
        )


def _set_filters(info, channels):
    """Store the highest high-pass and the lowest low-pass of the channels."""
    highpass = {channel.highpass for channel in channels if channel.highpass}
    lowpass = {channel.lowpass for channel in channels if channel.lowpass}
    if len(highpass) > 1 or len(lowpass) > 1:
        logger.info(
            "Channels have different filters: the highest high-pass and the "
            "lowest low-pass frequencies are stored"
        )
    if highpass:
        info["highpass"] = max(highpass)
    if lowpass:
        info["lowpass"] = min(min(lowpass), info["sfreq"] / 2)


def _subject_info(ds):
    """Return the subject info, from the Patient module."""
    subject_info = {}
    if ds.get("PatientID"):
        subject_info["his_id"] = str(ds.PatientID)
    if str(ds.get("PatientSex", "")) in _SEXES:
        subject_info["sex"] = _SEXES[str(ds.PatientSex)]
    birthday = _parse_date(ds.get("PatientBirthDate"))
    if birthday is not None:
        subject_info["birthday"] = birthday
    return subject_info


# --- Dates ----------------------------------------------------------------------------


def _timezone(ds):
    """Return the Timezone Offset From UTC of the dataset (PS3.3 C.12.1.1.8), or UTC."""
    value = str(ds.get("TimezoneOffsetFromUTC", "") or "").strip()
    if not value:
        return dt.UTC
    try:
        sign = {"+": 1, "-": -1}[value[0]]
        offset = dt.timedelta(hours=int(value[1:3]), minutes=int(value[3:5]))
    except (KeyError, ValueError):
        warn(f"Invalid Timezone Offset From UTC {value!r}: UTC assumed")
        return dt.UTC
    return dt.timezone(sign * offset)


def _parse_datetime(value, timezone):
    """Parse a DT value (PS3.5 6.2), in ``timezone`` unless it has its own offset."""
    from pydicom.valuerep import DT

    value = str(value or "").strip()
    try:
        date = DT(value) if value else None
    except ValueError:
        warn(f"Invalid DICOM date time {value!r}: ignored")
        return None
    if date is None:
        return None
    # a plain datetime, not pydicom's subclass
    return dt.datetime.combine(date.date(), date.time(), date.tzinfo or timezone)


def _parse_date(value):
    """Parse a DA value (PS3.5 6.2), or return ``None``."""
    from pydicom.valuerep import DA

    value = str(value or "").strip()
    try:
        date = DA(value) if value else None
    except ValueError:
        return None
    return None if date is None else dt.date(date.year, date.month, date.day)


# --- Annotations ----------------------------------------------------------------------


def _read_annotations(ds, groups, ch_names, duration, acquisition, orig_time):
    """Read the Waveform Annotation Sequence (PS3.3 C.10.10), or return ``None``.

    An item with a text (Unformatted Text Value) or a coded concept (Concept Name Code
    Sequence) is an annotation. An item without text that gives the value of a concept
    (Numeric Value or Concept Code Sequence) and has an Annotation Group Number is a
    value of its group: it goes to the ``extras`` of the first annotation of the group,
    under the name of the concept.
    """
    items = ds.get("WaveformAnnotationSequence") or []
    if not items:
        return None
    annotation_items, values = [], {}  # values: {group number: {name: value}}
    for item in items:
        value = _grouped_value(item)
        if value is None:
            annotation_items.append(item)
        else:
            group, name, value = value
            values.setdefault(group, {})[name] = value

    onsets, durations, descriptions, names, extras = [], [], [], [], []
    for item in annotation_items:
        description = _annotation_description(item)
        if not description:
            continue
        group = item.get("AnnotationGroupNumber")
        referenced = [int(v) for v in item.get("ReferencedWaveformChannels") or []]
        for onset, length in _temporal_ranges(
            item, groups, referenced, duration, acquisition
        ):
            onsets.append(onset)
            durations.append(length)
            descriptions.append(description)
            names.append(_referenced_names(referenced, groups, ch_names))
            # the values of a group go to its first annotation only
            extras.append(values.pop(int(group), {}) if group is not None else {})
    return Annotations(
        onsets,
        durations,
        descriptions,
        orig_time=orig_time,
        ch_names=names,
        extras=extras if any(extras) else None,
    )


def _grouped_value(item):
    """Return ``(group number, name, value)`` if the item is a value of its group."""
    concept = _first_item(item, "ConceptNameCodeSequence")
    code = _first_item(item, "ConceptCodeSequence")
    numeric = item.get("NumericValue")
    group = item.get("AnnotationGroupNumber")
    if _text(item) or concept is None or group is None:
        return None
    if numeric is None and code is None:
        return None
    value = _meaning(code) if numeric is None else _number(numeric)
    return int(group), _meaning(concept), value


def _annotation_description(item):
    """Return the text of an annotation, else the meaning of its coded concept."""
    text = _text(item)
    concept = _first_item(item, "ConceptNameCodeSequence")
    if text or concept is None:
        return text
    code = _first_item(item, "ConceptCodeSequence")
    return _meaning(concept) + (f": {code.get('CodeMeaning', '')}" if code else "")


def _temporal_ranges(item, groups, referenced, duration, acquisition):
    """Return the ``[(onset, duration)]`` of an annotation, in s (PS3.3 C.10.10.1.2).

    The positions are samples (of the first referenced group), time offsets or date
    times; the Temporal Range Type says how to read them. An annotation without any
    position is about the whole recording.
    """
    number = referenced[0] if referenced and 1 <= referenced[0] <= len(groups) else 1
    sfreq = groups[number - 1].sfreq
    if item.get("ReferencedSamplePositions") is not None:
        # 1-based positions; the last sample of a segment belongs to it
        positions = _as_list(item.ReferencedSamplePositions)
        times = [(int(position) - 1) / sfreq for position in positions]
        last_sample = 1 / sfreq
    elif item.get("ReferencedTimeOffsets") is not None:
        times = [float(offset) for offset in _as_list(item.ReferencedTimeOffsets)]
        last_sample = 0.0
    elif item.get("ReferencedDateTime") is not None and acquisition is not None:
        dates = [
            _parse_datetime(value, acquisition.tzinfo)
            for value in _as_list(item.ReferencedDateTime)
        ]
        times = [(date - acquisition).total_seconds() for date in dates if date]
        last_sample = 0.0
    else:
        return [(0.0, duration)]
    if not times:
        return []
    range_type = str(item.get("TemporalRangeType") or "SEGMENT")
    if range_type in ("POINT", "MULTIPOINT"):
        return [(time, 0.0) for time in times]
    if range_type == "BEGIN":
        return [(times[0], duration - times[0])]
    if range_type == "END":
        return [(0.0, times[0] + last_sample)]
    if range_type == "MULTISEGMENT":
        pairs = zip(times[0::2], times[1::2])
        return [(begin, end + last_sample - begin) for begin, end in pairs]
    return [(times[0], times[-1] + last_sample - times[0])]  # SEGMENT


def _referenced_names(referenced, groups, ch_names):
    """Return the channels of an annotation (empty: all), from (group, channel) pairs.

    Group and channel numbers start at 1; channel 0 means all the channels of the
    group. An annotation that only refers to whole groups is about all the channels.
    """
    pairs = list(zip(referenced[0::2], referenced[1::2]))
    if all(channel == 0 for _, channel in pairs):
        return ()
    names = []
    for number, channel in pairs:
        if not 1 <= number <= len(groups):
            continue
        group = groups[number - 1]
        indices = range(group.n_channels) if channel == 0 else [channel - 1]
        names += [ch_names[group.first + i] for i in indices if i < group.n_channels]
    return tuple(dict.fromkeys(names))


# --- pydicom helpers ------------------------------------------------------------------


def _first_item(item, keyword):
    """Return the first item of a sequence, or ``None``."""
    sequence = item.get(keyword) or []
    return sequence[0] if sequence else None


def _meaning(code):
    """Return the Code Meaning of a code (else its Code Value)."""
    return str(code.get("CodeMeaning", "") or code.get("CodeValue", ""))


def _text(item):
    """Return the Unformatted Text Value of an item (``""`` if none)."""
    return str(item.get("UnformattedTextValue") or "").strip()


def _number(value):
    """Return a Numeric Value (DS) as an int if it is one, else as a float."""
    text = str(value).strip()
    return int(text) if text.lstrip("+-").isdigit() else float(text)


def _as_list(value):
    """Return the values of an element, whether it has one value or several."""
    if isinstance(value, str) or not hasattr(value, "__iter__"):
        return [value]
    return list(value)
