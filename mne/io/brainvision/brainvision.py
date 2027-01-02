"""Conversion tool from BrainVision EEG to FIF."""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import configparser
import os
import os.path as op
import re
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Literal

import numpy as np

from ..._fiff.constants import FIFF
from ..._fiff.meas_info import _empty_info
from ..._fiff.utils import _mult_cal_one, _read_segments_file
from ...annotations import Annotations
from ...channels import make_dig_montage
from ...defaults import HEAD_SIZE_DEFAULT
from ...transforms import _sph_to_cart
from ...utils import (
    _check_dict_keys,
    _check_option,
    _check_range,
    _DefaultEventParser,
    _validate_type,
    _verbose_control,
    fill_doc_static,
    logger,
    warn,
)
from ..base import BaseRaw


@fill_doc_static("brainvision_overrides", "preload", "verbose")
class RawBrainVision(BaseRaw):
    """Raw object from Brain Vision EEG file.

    Parameters
    ----------
    vhdr_fname : path-like
        Path to the EEG header file.
    eog : list of (int | str) | tuple of (int | str)
        Names of channels or list of indices that should be designated EOG channels.
        Values should correspond to the header file. Default is ``('HEOGL', 'HEOGR',
        'VEOGb')``.
    misc : list of (int | str) | tuple of (int | str) | ``'auto'``
        Names of channels or list of indices that should be designated MISC channels.
        Values should correspond to the electrodes in the header file. If ``'auto'``,
        units in header file are used for inferring misc channels. Default is
        ``'auto'``.
    scale : float
        The scaling factor for EEG data. Unless specified otherwise by header file,
        units are in microvolts. Default scale factor is 1.
    ignore_marker_types : bool
        If ``True``, ignore marker types and only use marker descriptions. Default is
        ``False``.

        .. versionadded:: 1.8
    overrides : dict | None
        Optional overrides for values parsed from the ``.vhdr`` header. Used to
        read non-spec-compliant files where the header contradicts the actual
        layout. ``None`` (default) keeps stock behavior. Recognized keys:

        ``"data_fname"`` (path-like)
            Replaces ``[Common Infos] DataFile=``. Relative paths resolve against
            the directory of ``vhdr_fname``.
        ``"marker_fname"`` (path-like or ``False``)
            Replaces ``[Common Infos] MarkerFile=``. ``False`` skips annotation
            reading.
        ``"n_channels"`` (int)
            Replaces ``[Common Infos] NumberOfChannels``. For ``.ahdr`` files,
            this is the user-facing count.
        ``"sfreq"`` (float)
            Overrides the sampling frequency.
        ``"ch_names"`` (list[str])
            Replaces names from ``[Channel Infos]``. Length must equal
            ``n_channels`` (for ``.ahdr`` files, ``n_channels - 1`` is also
            accepted; the synthetic AHDR name is appended automatically).
        ``"units_fallback"`` (str, e.g. ``"µV"``)
            Recovers an incomplete ``[Channel Infos]`` section by filling missing
            entries with ``resolution=1.0`` and this unit; missing names become
            ``"Ch<N>"``.
        ``"data_orientation"`` (``"MULTIPLEXED"`` | ``"VECTORIZED"``)
            Replaces ``[Common Infos] DataOrientation=``.
        ``"data_format"`` (``"BINARY"`` | ``"ASCII"``)
            Replaces ``[Common Infos] DataFormat=``.
        ``"binary_format"`` (``"INT_16"`` | ``"INT_32"`` | ``"IEEE_FLOAT_32"``)
            Replaces ``[Binary Infos] BinaryFormat=``. Only consulted when the
            effective ``DataFormat`` is ``"BINARY"``.

        Each applied override is logged at INFO level. Unknown keys raise
        ``ValueError``.

        .. versionadded:: 1.13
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

    Attributes
    ----------
    impedances : dict
        A dictionary of all electrodes and their impedances.

    See Also
    --------
    mne.io.Raw : Documentation of attributes and methods.

    Notes
    -----
    If the BrainVision header file contains impedance measurements, these may be
    accessed using ``raw.impedances`` after reading using this function. However, this
    attribute will NOT be available after a save and re-load of the data. That is, it is
    only available when reading data directly from the BrainVision header file.

    BrainVision markers consist of a type and a description (in addition to other fields
    like onset and duration). In contrast, annotations in MNE only have a description.
    Therefore, a BrainVision marker of type "Stimulus" and description "S  1" will be
    converted to an annotation "Stimulus/S  1" by default. If you want to ignore the
    type and instead only use the description, set ``ignore_marker_types=True``, which
    will convert the same marker to an annotation "S  1".

    The first marker in a BrainVision file is usually a "New Segment" marker, which
    contains the recording time. This time is stored in the ``info['meas_date']``
    attribute of the returned object and is not converted to an annotation.
    """

    _extra_attributes = ("impedances",)

    @_verbose_control
    def __init__(
        self,
        vhdr_fname,
        eog=("HEOGL", "HEOGR", "VEOGb"),
        misc="auto",
        scale=1.0,
        ignore_marker_types=False,
        overrides=None,
        preload=False,
        verbose=None,
    ):  # noqa: D107
        overrides = _validate_overrides(overrides)
        # Channel info and events
        logger.info(f"Extracting parameters from {vhdr_fname}...")
        hdr_fname = op.abspath(vhdr_fname)
        ext = op.splitext(hdr_fname)[-1]
        ahdr_format = True if ext == ".ahdr" else False
        (
            info,
            data_fname,
            fmt,
            order,
            n_samples,
            mrk_fname,
            montage,
            orig_units,
        ) = _get_hdr_info(hdr_fname, eog, misc, scale, overrides)

        with open(data_fname, "rb") as f:
            if isinstance(fmt, dict):  # ASCII, this will be slow :(
                if order == "F":  # multiplexed, channels in columns
                    n_skip = 0
                    for _ in range(int(fmt["skiplines"])):
                        n_skip += len(f.readline())
                    offsets = np.cumsum([n_skip] + [len(line) for line in f])
                    n_samples = len(offsets) - 1
                elif order == "C":  # vectorized, channels, in rows
                    raise NotImplementedError()
            else:
                n_data_ch = int(info["nchan"])
                f.seek(0, os.SEEK_END)
                declared_samples = n_samples
                n_bytes = f.tell()
                dtype_bytes = _fmt_byte_dict[fmt]
                offsets = None
                frame_size = dtype_bytes * n_data_ch
                n_samples, remainder = divmod(n_bytes, frame_size)

                if order == "F" and not ahdr_format:
                    if remainder:
                        warn(
                            "BrainVision binary file contains an incomplete sample "
                            f"frame. Ignoring {remainder} trailing byte(s)."
                        )
                    if (
                        declared_samples is not None
                        and declared_samples > 0
                        and declared_samples != n_samples
                    ):
                        warn(
                            f"Header DataPoints={declared_samples} does not match "
                            f"the {n_samples} samples in the binary file."
                        )

        orig_format = "single" if isinstance(fmt, dict) else fmt
        raw_extras = dict(offsets=offsets, fmt=fmt, order=order, n_samples=n_samples)
        if not isinstance(fmt, dict):
            # Read in cache-sized blocks rather than one huge one.
            raw_extras["max_block_samples"] = max(
                1, 8 * 1024**2 // dtype_bytes // n_data_ch
            )
        super().__init__(
            info,
            last_samps=[n_samples - 1],
            filenames=[data_fname],
            orig_format=orig_format,
            preload=preload,
            verbose=verbose,
            raw_extras=[raw_extras],
            orig_units=orig_units,
        )

        self.set_montage(montage)

        settings, _, _, _, _ = _aux_hdr_info(hdr_fname, sfreq_override=info["sfreq"])
        split_settings = settings.splitlines()
        self.impedances = _parse_impedance(split_settings, self.info["meas_date"])

        if mrk_fname is not None:
            annots = _read_annotations_brainvision(
                mrk_fname,
                info["sfreq"],
                ignore_marker_types=ignore_marker_types,
                ch_names=info["ch_names"],
            )
            self.set_annotations(annots)

        # Drop the fake ahdr channel if needed
        if ahdr_format:
            self.drop_channels(_AHDR_CHANNEL_NAME)

    def _read_segment_file(self, data, idx, fi, start, stop, cals, mult):
        """Read a chunk of raw data."""
        # read data
        n_data_ch = self._raw_extras[fi]["orig_nchan"]
        fmt = self._raw_extras[fi]["fmt"]
        if self._raw_extras[fi]["order"] == "C":
            _read_segments_c(self, data, idx, fi, start, stop, cals, mult)
        elif isinstance(fmt, str):
            dtype = _fmt_dtype_dict[fmt]
            _read_segments_file(
                self,
                data,
                idx,
                fi,
                start,
                stop,
                cals,
                mult,
                dtype=dtype,
                n_channels=n_data_ch,
                max_block_samples=self._raw_extras[fi]["max_block_samples"],
            )
        else:
            offsets = self._raw_extras[fi]["offsets"]
            with open(self.filenames[fi], "rb") as fid:
                fid.seek(offsets[start])
                block = np.empty((n_data_ch, stop - start))
                for ii in range(stop - start):
                    line = fid.readline().decode("ASCII")
                    line = line.strip()

                    # Not sure why we special-handle the "," character here, but let's
                    # just keep this for historical and backward- compat reasons
                    if (
                        isinstance(fmt, dict)
                        and "decimalsymbol" in fmt
                        and fmt["decimalsymbol"] != "."
                    ):
                        line = line.replace(",", ".")

                    if " " in line:
                        line_data = line.split()
                    elif "," in line:
                        # likely exported from BrainVision Analyzer?
                        line_data = line.split(",")
                    else:
                        raise RuntimeError(
                            "Unknown BrainVision data format encountered. "
                            "Please contact the MNE-Python developers."
                        )

                    block[:n_data_ch, ii] = [float(part) for part in line_data]
            _mult_cal_one(data, block, idx, cals, mult)


def _read_segments_c(raw, data, idx, fi, start, stop, cals, mult):
    """Read chunk of vectorized raw data."""
    n_samples = raw._raw_extras[fi]["n_samples"]
    fmt = raw._raw_extras[fi]["fmt"]
    dtype = _fmt_dtype_dict[fmt]
    n_bytes = _fmt_byte_dict[fmt]
    n_channels = raw._raw_extras[fi]["orig_nchan"]
    block = np.zeros((n_channels, stop - start))
    with open(raw.filenames[fi], "rb", buffering=0) as fid:
        ids = np.arange(idx.start, idx.stop) if isinstance(idx, slice) else idx
        for ch_id in ids:
            fid.seek(start * n_bytes + ch_id * n_bytes * n_samples)
            block[ch_id] = np.fromfile(fid, dtype, stop - start)
    _mult_cal_one(data, block, idx, cals, mult)


def _read_mrk(fname):
    """Read annotations from a vmrk/amrk file.

    Parameters
    ----------
    fname : str
        vmrk/amrk file to be read.

    Returns
    -------
    onset : list of float
        The onsets in seconds.
    duration : list of float
        The onsets in seconds.
    type_ : list of str
        The marker types.
    description : list of str
        The marker descriptions.
    ch_num : list of int
        The 1-based channel numbers. 0 means that a marker applies to all channels.
    date_str : str
        The recording time. Defaults to empty string if no recording time is found.
    """
    # read marker file
    with open(fname, "rb") as fid:
        txt = fid.read()

    # we don't actually need to know the encoding for the header line. the characters in
    # it all belong to ASCII and are thus the same in Latin-1 and UTF-8
    header = txt.decode("ascii", "ignore").split("\n")[0].strip()
    _check_bv_version(header, "marker")

    # although the markers themselves are guaranteed to be ASCII (they consist of
    # numbers and a few reserved words), we should still decode the file properly here
    # because other (currently unused) blocks are not guaranteed to be ASCII

    try:
        # if there is an explicit codepage set, use it; we pretend like it's ASCII when
        # searching for the codepage
        cp_setting = re.search(
            "Codepage=(.+)", txt.decode("ascii", "ignore"), re.IGNORECASE & re.MULTILINE
        )
        codepage = "utf-8"
        if cp_setting:
            codepage = cp_setting.group(1).strip()
        # BrainAmp Recorder also uses ANSI codepage; an ANSI codepage raises a
        # LookupError exception; Python recognize ANSI decoding as cp1252
        if codepage == "ANSI":
            codepage = "cp1252"
        decoded = txt.decode(codepage)
    except UnicodeDecodeError:
        # if UTF-8 (new standard) or explicit codepage setting fails, fallback to
        # Latin-1, which is Windows default and implicit standard in older recordings
        decoded = txt.decode("latin-1")
    txt = decoded

    # extract Marker Infos block
    onset, duration, type_, description, ch_num = [], [], [], [], []
    date_str = ""

    m = re.search(r"\[Marker Infos\]", txt, re.IGNORECASE)
    if not m:
        return onset, duration, type_, description, ch_num, date_str

    mk_txt = txt[m.end() :]
    m = re.search(r"^\[.*\]$", mk_txt)
    if m:
        mk_txt = mk_txt[: m.start()]

    # extract event information
    items = re.findall(r"^Mk\d+=(.*)", mk_txt, re.MULTILINE)
    for info in items:
        info_data = info.split(",")
        mtype, mdesc, this_onset, this_duration = info_data[:4]
        # commas in mtype and mdesc are handled as "\1", convert back to comma
        mtype = mtype.replace(r"\1", ",")
        mdesc = mdesc.replace(r"\1", ",")
        if date_str == "" and len(info_data) == 5 and mtype == "New Segment":
            # to handle the origin of time and handle the presence of multiple New
            # Segment annotations, we only keep the first one that is different from an
            # empty string for date_str
            date_str = info_data[-1]

        this_duration = int(this_duration) if this_duration.isdigit() else 0
        duration.append(this_duration)
        onset.append(int(this_onset) - 1)  # BV is 1-indexed, not 0-indexed
        type_.append(mtype)
        description.append(mdesc)
        this_ch_num = info_data[4].strip() if len(info_data) > 4 else ""
        ch_num.append(int(this_ch_num) if this_ch_num.isdigit() else 0)

    return onset, duration, type_, description, ch_num, date_str


def _read_annotations_brainvision(
    fname, sfreq="auto", ignore_marker_types=False, ch_names=None
):
    """Create Annotations from BrainVision vmrk/amrk.

    This function reads a .vmrk or .amrk file and creates an :class:`mne.Annotations`
    object.

    Parameters
    ----------
    fname : str | object
        The path to the .vmrk/.amrk file.
    sfreq : float | 'auto'
        The sampling frequency in the file. This is necessary because Annotations are
        expressed in seconds and vmrk/amrk files are in samples. If set to 'auto' then
        the sfreq is taken from the .vhdr/.ahdr file with the same name (without file
        extension). So data.vmrk/amrk looks for sfreq in data.vhdr or, if it does not
        exist, in data.ahdr.
    ignore_marker_types : bool
        If True, ignore marker types and only use marker descriptions. Default is False.
    ch_names : list of str | None
        The channel names in the order of the header file. If None (default), the
        annotations apply to all channels.

    Returns
    -------
    annotations : instance of Annotations
        The annotations present in the file.
    """
    onset, duration, type_, description, ch_num, date_str = _read_mrk(fname)
    orig_time = _str_to_meas_date(date_str)

    if sfreq == "auto":
        hdr_fname = op.splitext(fname)[0] + ".vhdr"
        # if vhdr file does not exist assume that the format is ahdr
        if not op.exists(hdr_fname):
            hdr_fname = op.splitext(fname)[0] + ".ahdr"
        logger.info(f"Finding 'sfreq' from header file: {hdr_fname}")
        _, _, _, info, _ = _aux_hdr_info(hdr_fname)
        sfreq = info["sfreq"]

    # skip the first "New Segment" marker (as it only contains the recording time)
    if len(type_) > 0 and type_[0] == "New Segment":
        onset = onset[1:]
        duration = duration[1:]
        type_ = type_[1:]
        description = description[1:]
        ch_num = ch_num[1:]

    annot_ch_names = None
    if ch_names is not None:
        # a marker for several channels is stored once per channel
        markers, annot_ch_names, channel_specific = [], [], {}
        for *marker, num in zip(onset, duration, type_, description, ch_num):
            this_ch_names = [ch_names[num - 1]] if 0 < num <= len(ch_names) else []
            known = channel_specific.get(tuple(marker), [])
            if this_ch_names and known and this_ch_names[0] not in known:
                known.extend(this_ch_names)
                continue
            if this_ch_names:
                channel_specific[tuple(marker)] = this_ch_names
            markers.append(marker)
            annot_ch_names.append(this_ch_names)
        onset, duration, type_, description = zip(*markers) if markers else ([],) * 4

    onset = np.array(onset, dtype=float) / sfreq
    duration = np.array(duration, dtype=float) / sfreq
    if not ignore_marker_types:
        description = [f"{t}/{d}" for t, d in zip(type_, description)]
    annotations = Annotations(
        onset=onset,
        duration=duration,
        description=description,
        orig_time=orig_time,
        ch_names=annot_ch_names,
    )
    return annotations


def _check_bv_version(header, kind):
    """Check the header version."""
    _data_err = (
        "MNE-Python currently only supports %s versions 1.0 and 2.0, got unparsable "
        "%r. Contact MNE-Python developers for support."
    )
    # optional space, optional Core or V-Amp, optional Exchange, Version/Header,
    # optional comma, 1/2
    _data_re = r"Brain ?Vision( Core| V-Amp)? Data( Exchange)? %s File,? Version %s\.0"

    assert kind in ("header", "marker")

    for version in range(1, 3):
        this_re = _data_re % (kind.capitalize(), version)
        if re.search(this_re, header) is not None:
            return version
    else:
        if header == "":
            warn(f"Missing header in {kind} file.")
        else:
            warn(_data_err % (kind, header))


_OVERRIDES_VALID_KEYS = frozenset(
    {
        "data_fname",
        "marker_fname",
        "n_channels",
        "sfreq",
        "ch_names",
        "units_fallback",
        "data_orientation",
        "data_format",
        "binary_format",
    }
)


def _validate_overrides(overrides):
    """Validate the ``overrides`` dict for ``read_raw_brainvision``."""
    _validate_type(overrides, (dict, None), "overrides")
    if overrides is None:
        return {}
    _check_dict_keys(
        overrides, _OVERRIDES_VALID_KEYS, "override key(s)", "valid override keys"
    )

    def _name(key):
        return f"overrides['{key}']"

    type_specs = {
        "data_fname": "path-like",
        "n_channels": "int-like",
        "sfreq": "numeric",
        "ch_names": (list, tuple),
        "units_fallback": str,
    }
    for key, type_ in type_specs.items():
        if key in overrides:
            _validate_type(overrides[key], type_, _name(key))

    range_specs = {
        "n_channels": dict(min_val=1, max_val=np.inf),
        "sfreq": dict(min_val=0, max_val=np.inf, min_inclusive=False),
    }
    for key, kw in range_specs.items():
        if key in overrides:
            _check_range(overrides[key], name=_name(key), **kw)

    enum_specs = {
        "data_orientation": tuple(_orientation_dict),
        "data_format": ("BINARY", "ASCII"),
        "binary_format": tuple(_fmt_dict),
    }
    for key, allowed in enum_specs.items():
        if key in overrides:
            _check_option(_name(key), overrides[key], allowed)

    # marker_fname accepts False as a sentinel for "skip annotations"
    if "marker_fname" in overrides and overrides["marker_fname"] is not False:
        _validate_type(
            overrides["marker_fname"],
            "path-like",
            _name("marker_fname"),
            extra="(or False to skip annotation reading)",
        )
    # ch_names: per-element type + uniqueness
    if "ch_names" in overrides:
        for i, name in enumerate(overrides["ch_names"]):
            _validate_type(name, str, f"overrides['ch_names'][{i}]")
        if len(set(overrides["ch_names"])) != len(overrides["ch_names"]):
            raise ValueError("overrides['ch_names'] must contain unique names")

    return overrides


_orientation_dict = dict(MULTIPLEXED="F", VECTORIZED="C")
_fmt_dict = dict(INT_16="short", INT_32="int", IEEE_FLOAT_32="single")
_fmt_byte_dict = dict(short=2, int=4, single=4)
_fmt_dtype_dict = dict(short="<i2", int="<i4", single="<f4")
_unit_dict = {
    "V": 1.0,  # V stands for Volt
    "µV": 1e-6,
    "uV": 1e-6,
    "mV": 1e-3,
    "nV": 1e-9,
    "C": 1,  # C stands for Celsius
    "°C": 1,  # degrees Celsius
    "n/a": 1,  # unit "not available" (or applicable)
    "µS": 1e-6,  # S stands for Siemens
    "uS": 1e-6,
    "ARU": 1,  # ARU is the unity for the breathing data
    "S": 1,
    "N": 1,
}  # Newton


def _str_to_meas_date(date_str):
    date_str = date_str.strip()

    if date_str in ["", "0", "00000000000000000000"]:
        return None

    # these calculations are in naive time but should be okay since they are relative
    # (subtraction below)
    try:
        meas_date = datetime.strptime(date_str, "%Y%m%d%H%M%S%f")
    except ValueError as e:
        if "does not match format" in str(e):
            return None
        else:
            raise

    meas_date = meas_date.replace(tzinfo=UTC)
    return meas_date


_MISSING = object()


def _hdr_get(cfg, section, option, overrides, key, *, getter="get", missing=_MISSING):
    """Read header value or apply ``overrides[key]``; log when overriding."""
    fn = getattr(cfg, getter)
    if key in overrides:
        try:
            original = fn(section, option)
        except (configparser.NoOptionError, configparser.NoSectionError):
            original = "(missing)"
        logger.info(f"Overriding {option} {original!r} -> {overrides[key]!r}")
        return overrides[key]
    try:
        return fn(section, option)
    except (configparser.NoOptionError, configparser.NoSectionError):
        if missing is _MISSING:
            raise
        return missing


def _aux_hdr_info(hdr_fname, sfreq_override=None):
    """Aux function for _get_hdr_info."""
    with open(hdr_fname, "rb") as f:
        # extract the first section to resemble a cfg
        header = f.readline()
        codepage = "utf-8"
        # we don't actually need to know the coding for the header line; the characters
        # in it all belong to ASCII and are thus the same in Latin-1 and UTF-8
        header = header.decode("ascii", "ignore").strip()
        _check_bv_version(header, "header")

        settings = f.read()
        try:
            # if there is an explicit codepage set, use it
            # we pretend like it's ASCII when searching for the codepage
            cp_setting = re.search(
                "Codepage=(.+)",
                settings.decode("ascii", "ignore"),
                re.IGNORECASE & re.MULTILINE,
            )
            if cp_setting:
                codepage = cp_setting.group(1).strip()
            # BrainAmp Recorder also uses ANSI codepage; an ANSI codepage raises a
            # LookupError exception; Python recognize ANSI decoding as cp1252
            if codepage == "ANSI":
                codepage = "cp1252"
            decoded = settings.decode(codepage)
        except UnicodeDecodeError:
            # if UTF-8 (new standard) or explicit codepage setting fails, fallback to
            # Latin-1, which is Windows default and implicit standard in older
            # recordings
            decoded = settings.decode("latin-1")
        settings = decoded

    if settings.find("[Comment]") != -1:
        params, settings = settings.split("[Comment]")
    else:
        params, settings = settings, ""
    cfg = configparser.ConfigParser(interpolation=None)
    with StringIO(params) as fid:
        cfg.read_file(fid)

    # get sampling info
    # Sampling interval is given in microsec
    cinfostr = "Common Infos"
    if not cfg.has_section(cinfostr):
        cinfostr = "Common infos"  # NeurOne BrainVision export workaround

    # Sampling interval is given in microsec. Try cfg first so we can report
    # the original value when the caller passes ``sfreq_override``.
    try:
        cfg_sfreq = 1e6 / cfg.getfloat(cinfostr, "SamplingInterval")
    except (configparser.NoOptionError, configparser.NoSectionError) as exc:
        if sfreq_override is None:
            raise RuntimeError(
                f"Could not parse SamplingInterval from {hdr_fname}: {exc}. "
                "Pass overrides={'sfreq': <value>} to read_raw_brainvision to "
                "supply it explicitly."
            ) from exc
        cfg_sfreq = None
    sfreq = sfreq_override if sfreq_override is not None else cfg_sfreq
    info = _empty_info(sfreq)
    info._unlocked = False
    return settings, cfg, cinfostr, info, cfg_sfreq


def _find_filter_cols(header_line):
    """Find the (highpass, lowpass) column indices in a ``[Comment]`` table header."""
    header = re.split(r"\s\s+", header_line)
    cols = [
        next((i for i, col in enumerate(header) if col.startswith(name)), None)
        for name in ("Low Cutoff", "High Cutoff")
    ]
    return None if None in cols else tuple(cols)


@fill_doc_static("info_not_none")
def _get_hdr_info(hdr_fname, eog, misc, scale, overrides=None):
    """Extract all the information from the header file.

    Parameters
    ----------
    hdr_fname : str
        Raw EEG header to be read.
    eog : list of str
        Names of channels that should be designated EOG channels. Names should
        correspond to the header file.
    misc : list or tuple of str | 'auto'
        Names of channels or list of indices that should be designated MISC channels.
        Values should correspond to the electrodes in the header file. If 'auto', units
        in header file are used for inferring misc channels. Default is ``'auto'``.
    scale : float
        The scaling factor for EEG data. Unless specified otherwise by header file,
        units are in microvolts. Default scale factor is 1.
    overrides : dict | None
        Validated dict of header overrides (see :func:`read_raw_brainvision`).

    Returns
    -------
    info : mne.Info
        The :class:`mne.Info` object with information about the
        sensors and methods of measurement.
    data_fname : str
        Path to the binary data file.
    fmt : str
        The format of the binary data file.
    order : str
        Orientation of the binary data.
    n_samples : int
        Number of data points in the binary data file.
    mrk_fname : str | None
        Path to the marker file. ``None`` when ``overrides['marker_fname']`` is
        ``False``, signalling that the caller should skip annotation reading.
    montage : DigMontage
        Coordinates of the channels, if present in the header file.
    orig_units : dict
        Dictionary mapping channel names to their units as specified in the header file.
        Example: {'FC1': 'nV'}
    """
    overrides = {} if overrides is None else overrides
    scale = float(scale)
    ext = op.splitext(hdr_fname)[-1]
    ahdr_format = ext == ".ahdr"
    if ext not in (".vhdr", ".ahdr"):
        raise OSError(
            "The header file must be given to read the data, not a file with extension "
            f"'{ext}'."
        )

    settings, cfg, cinfostr, info, cfg_sfreq = _aux_hdr_info(
        hdr_fname, sfreq_override=overrides.get("sfreq")
    )
    info._unlocked = True
    if "sfreq" in overrides:
        if cfg_sfreq is None:
            logger.info(
                f"SamplingInterval not parseable from header; using "
                f"overrides['sfreq']={overrides['sfreq']} Hz"
            )
        else:
            logger.info(f"Overriding sfreq {cfg_sfreq} Hz -> {overrides['sfreq']} Hz")

    order = _hdr_get(cfg, cinfostr, "DataOrientation", overrides, "data_orientation")
    if order not in _orientation_dict:
        raise NotImplementedError(f"Data Orientation {order} is not supported")
    order = _orientation_dict[order]

    data_format = _hdr_get(cfg, cinfostr, "DataFormat", overrides, "data_format")
    if data_format == "BINARY":
        fmt = _hdr_get(cfg, "Binary Infos", "BinaryFormat", overrides, "binary_format")
        if fmt not in _fmt_dict:
            raise NotImplementedError(f"Datatype {fmt} is not supported")
        fmt = _fmt_dict[fmt]
    else:
        if order == "C":  # channels in rows
            raise NotImplementedError(
                "BrainVision files with ASCII data in vectorized order (i.e. channels "
                "in rows) are not supported yet."
            )
        fmt = {key: cfg.get("ASCII Infos", key) for key in cfg.options("ASCII Infos")}

    # locate EEG binary file and marker file for the stim channel
    path = op.dirname(hdr_fname)
    data_fname = op.join(
        path, _hdr_get(cfg, cinfostr, "DataFile", overrides, "data_fname")
    )

    if overrides.get("marker_fname") is False:
        logger.info("Overriding MarkerFile -> skipped")
        mrk_fname = None
    else:
        mrk = _hdr_get(
            cfg, cinfostr, "MarkerFile", overrides, "marker_fname", missing=""
        )
        mrk_fname = op.join(path, mrk) if mrk else None
        # Recover from a stale MarkerFile= reference (common after BIDS renames).
        if mrk_fname and not op.isfile(mrk_fname):
            sibling = op.splitext(hdr_fname)[0] + ".vmrk"
            found = op.isfile(sibling)
            tail = f"using {op.basename(sibling)!r}" if found else "no annotations"
            warn(f"MarkerFile {op.basename(mrk_fname)!r} not found; {tail}.")
            mrk_fname = sibling if found else None

    # Try to get measurement date from marker file
    # Usually saved with a marker "New Segment", see BrainVision documentation
    regexp = r"^Mk\d+=New Segment,.*,\d+,\d+,-?\d+,(\d{20})$"
    info["meas_date"] = None
    if mrk_fname is not None:
        with open(mrk_fname) as tmp_mrk_f:
            lines = tmp_mrk_f.readlines()

        for line in lines:
            match = re.findall(regexp, line.strip())
            # Always take first measurement date we find
            if match:
                date_str = match[0]
                info["meas_date"] = _str_to_meas_date(date_str)
                break

    # load channel labels
    nchan = _hdr_get(
        cfg, cinfostr, "NumberOfChannels", overrides, "n_channels", getter="getint"
    )
    if ahdr_format:
        # add one fake channel for ahdr format
        nchan += 1
    n_samples = None
    if order == "F" and isinstance(fmt, str) and not ahdr_format:
        try:
            n_samples = cfg.getint(cinfostr, "DataPoints", fallback=None)
        except ValueError:
            # Preserve compatibility with malformed optional header fields.
            pass
    if order == "C":
        try:
            n_samples = cfg.getint(cinfostr, "DataPoints")
        except configparser.NoOptionError:
            warn(
                "No info on DataPoints found. Inferring number of  samples from the "
                "data file size."
            )
            with open(data_fname, "rb") as fid:
                fid.seek(0, 2)
                n_bytes = fid.tell()
                assert isinstance(fmt, str)
                n_samples = n_bytes // _fmt_byte_dict[fmt] // nchan

    ch_names = [""] * nchan
    cals = np.empty(nchan)
    ranges = np.empty(nchan)
    cals.fill(np.nan)
    ch_dict = dict()
    misc_chs = dict()
    orig_units = dict()
    dropped_ci_rows = 0
    for chan, props in cfg.items("Channel Infos"):
        n = int(re.findall(r"ch(\d+)", chan)[0]) - 1
        if n >= nchan:
            dropped_ci_rows += 1
            continue
        props = props.split(",")

        # default to µV, following the BV specs; the unit is only allowed to be
        # something else if explicitly stated (cf. EEGLAB export below)
        if len(props) < 4:
            # deal with older files, which have no unit property
            props += ("µV",)
        elif props[3] == "":
            # deal with files where the unit property is simply empty, which
            # are created e.g. by PyCorder
            props[3] = "µV"

        name, _, resolution, unit = props[:4]
        # in BrainVision, commas in channel names are encoded as "\1"
        name = name.replace(r"\1", ",")
        ch_dict[chan] = name
        ch_names[n] = name
        if resolution == "":
            if not unit:  # For truncated vhdrs (e.g. EEGLAB export)
                resolution = 0.000001
            else:
                resolution = 1.0  # for files with units specified, but not res
        unit = unit.replace("\xc2", "")  # Remove unwanted control characters
        unit = unit.replace("\u03bc", "\xb5")  # Greek mu -> micro sign
        orig_units[name] = unit  # Save the original units to expose later
        cals[n] = float(resolution)
        ranges[n] = _unit_dict.get(unit, 1) * scale
        if unit not in ("V", "mV", "µV", "uV", "nV"):
            misc_chs[name] = FIFF.FIFF_UNIT_CEL if unit == "C" else FIFF.FIFF_UNIT_NONE
    if dropped_ci_rows:
        warn(
            f"n_channels override ({nchan}) dropped {dropped_ci_rows} trailing "
            f"[Channel Infos] entry(ies)."
        )

    if ahdr_format:
        ch_dict[_AHDR_CHANNEL_NAME] = _AHDR_CHANNEL_NAME
        ch_names[-1] = _AHDR_CHANNEL_NAME
        orig_units[_AHDR_CHANNEL_NAME] = "V"
        cals[-1] = 1.0
        ranges[-1] = 1

    misc = list(misc_chs.keys()) if misc == "auto" else misc

    # create montage: 'Coordinates' section in VHDR/AHDR file corresponds to "BVEF"
    # BrainVision Electrode File. The data are based on BrainVision Analyzer coordinate
    # system: Defined between standard electrode positions: X-axis from T7 to T8, Y-axis
    # from Oz to Fpz, Z-axis orthogonal from XY-plane through Cz, fit to a sphere if
    # idealized (when radius=1), specified in mm
    montage = None
    if cfg.has_section("Coordinates"):
        montage_pos = list()
        montage_names = list()
        to_misc = list()
        # Go through channels
        for ch in cfg.items("Coordinates"):
            ch_name = ch_dict[ch[0]]
            montage_names.append(ch_name)
            # 1: radius, 2: theta, 3: phi
            rad, theta, phi = (float(c) for c in ch[1].split(","))
            pol = np.deg2rad(theta)
            az = np.deg2rad(phi)
            # Coordinates could be "idealized" (spherical head model)
            if rad == 1:
                # scale up to realistic head radius: *1000 to convert m to mm
                rad *= HEAD_SIZE_DEFAULT * 1000
            pos = _sph_to_cart(np.array([[rad, az, pol]]))[0]
            if (pos == 0).all() and ch_name not in list(eog) + misc:
                to_misc.append(ch_name)
            montage_pos.append(pos)
        # Make a montage, normalizing from BrainVision units "mm" to "m", the unit used
        # for montages in MNE
        montage_pos = np.array(montage_pos) / 1e3
        montage = make_dig_montage(
            ch_pos=dict(zip(montage_names, montage_pos)), coord_frame="head"
        )
        if len(to_misc) > 0:
            misc += to_misc
            warn(
                f"No coordinate information found for channels {to_misc}. Setting "
                "channel types to misc. To avoid this warning, set channel types "
                "explicitly."
            )

    synthesized_chs: set[str] = set()
    if np.isnan(cals).any():
        missing_idx = np.where(np.isnan(cals))[0]
        units_fallback = overrides.get("units_fallback")
        if units_fallback is None:
            raise RuntimeError(
                f"Incomplete [Channel Infos]: missing entries at indices "
                f"{missing_idx.tolist()}. Pass overrides={{'units_fallback': "
                f"'<unit>'}} (e.g. 'µV') to recover with default values."
            )
        fallback_range = _unit_dict.get(units_fallback, 1) * scale
        for n in missing_idx:
            if not ch_names[n]:
                ch_names[n] = f"Ch{n + 1}"
            cals[n] = 1.0
            ranges[n] = fallback_range
            orig_units[ch_names[n]] = units_fallback
            synthesized_chs.add(ch_names[n])
            if (
                units_fallback not in ("V", "mV", "µV", "uV", "nV")
                and ch_names[n] not in misc
            ):
                misc.append(ch_names[n])
        logger.info(
            f"Filled {len(missing_idx)} missing [Channel Infos] entries with "
            f"resolution=1.0, unit={units_fallback!r}"
        )

    # Attempts to extract filtering info from header. If not found, both are set to
    # zero.
    settings = settings.splitlines()
    idx = None

    if "Channels" in settings:
        idx = settings.index("Channels")
        settings = settings[idx + 1 :]
        for idx, setting in enumerate(settings):
            if re.match(r"#\s+Name", setting):
                break
            else:
                idx = None
        # the Comment section is free text, so the table might lack filter columns
        cols = None if idx is None else _find_filter_cols(settings[idx])
        if cols is None:
            idx = None
        else:
            hp_col, lp_col = cols

    # If software filters are active, then they override the hardware setup; we still
    # want to be able to double check the channel names for alignment purposes, we keep
    # track of the hardware setting idx
    idx_amp = idx
    filter_list_has_ch_name = True

    if "S o f t w a r e  F i l t e r s" in settings:
        idx = settings.index("S o f t w a r e  F i l t e r s")
        for idx, setting in enumerate(settings[idx + 1 :], idx + 1):
            if re.match(r"#\s+Low Cutoff", setting) and (
                cols := _find_filter_cols(setting)
            ):
                hp_col, lp_col = cols
                filter_list_has_ch_name = False
                warn(
                    "Online software filter detected. Using software filter settings "
                    "and ignoring hardware values"
                )
                break
            else:
                idx = idx_amp

    if idx:
        lowpass = []
        highpass = []

        # for newer BV files, the unit is specified for every channel separated by a
        # single space, while for older files, the unit is specified in the column
        # headers
        divider = r"\s+"
        if "Resolution / Unit" in settings[idx]:
            shift = 1  # shift for unit
        else:
            shift = 0

        # Extract filter units and convert from seconds to Hz if necessary. this cannot
        # be done as post-processing as the inverse t-f relationship means that the
        # min/max comparisons don't make sense unless we know the units.
        #
        # For reasoning about the s to Hz conversion, see this reference:
        # `Ebersole, J. S., & Pedley, T. A. (Eds.). (2003).
        # Current practice of clinical electroencephalography.
        # Lippincott Williams & Wilkins.`, page 40-41
        header = re.split(r"\s\s+", settings[idx])
        hp_s = "[s]" in header[hp_col]
        lp_s = "[s]" in header[lp_col]

        for i, ch in enumerate(ch_names, 1):
            if ahdr_format and i == len(ch_names) and ch == _AHDR_CHANNEL_NAME:
                break
            if ch in synthesized_chs:
                continue
            # double check alignment with channel by using the hw settings
            assert idx_amp is not None
            if idx == idx_amp:
                line_amp = settings[idx + i]
            else:
                line_amp = settings[idx_amp + i]
            assert line_amp.find(ch) > -1

            # Correct shift for channel names with spaces
            # Header already gives 1 therefore has to be subtracted
            if filter_list_has_ch_name:
                ch_name_parts = re.split(divider, ch)
                real_shift = shift + len(ch_name_parts) - 1
            else:
                real_shift = shift

            line = re.split(divider, settings[idx + i])
            highpass.append(line[hp_col + real_shift])
            lowpass.append(line[lp_col + real_shift])

        if len(highpass) == 0:
            pass
        elif len(set(highpass)) == 1:
            if highpass[0] in ("NaN", "Off"):
                pass  # Placeholder for future use. Highpass set in _empty_info
            elif highpass[0] == "DC":
                info["highpass"] = 0.0
            else:
                info["highpass"] = float(highpass[0])
                if hp_s:
                    # filter time constant t [secs] to Hz conversion: 1/2*pi*t
                    info["highpass"] = 1.0 / (2 * np.pi * info["highpass"])

        else:
            heterogeneous_hp_filter = True
            if hp_s:
                # We convert channels with disabled filters to having highpass relaxed /
                # no filters
                highpass = [
                    float(filt) if filt not in ("NaN", "Off", "DC") else np.inf
                    for filt in highpass
                ]
                info["highpass"] = np.max(np.array(highpass, dtype=np.float64))
                # Conveniently enough 1 / np.inf = 0.0, so this works for DC / no
                # highpass filter
                # filter time constant t [secs] to Hz conversion: 1/2*pi*t
                info["highpass"] = 1.0 / (2 * np.pi * info["highpass"])

                # not exactly the cleanest use of FP, but this makes us more
                # conservative in *not* warning.
                if info["highpass"] == 0.0 and len(set(highpass)) == 1:
                    # not actually heterogeneous in effect
                    # ... just heterogeneously disabled
                    heterogeneous_hp_filter = False
            else:
                highpass = [
                    float(filt) if filt not in ("NaN", "Off", "DC") else 0.0
                    for filt in highpass
                ]
                info["highpass"] = np.min(np.array(highpass, dtype=np.float64))
                if info["highpass"] == 0.0 and len(set(highpass)) == 1:
                    # not actually heterogeneous in effect
                    # ... just heterogeneously disabled
                    heterogeneous_hp_filter = False

            if heterogeneous_hp_filter:
                warn(
                    "Channels contain different highpass filters. Lowest (weakest) "
                    f"filter setting ({info['highpass']:0.2f} Hz) will be stored."
                )

        if len(lowpass) == 0:
            pass
        elif len(set(lowpass)) == 1:
            if lowpass[0] in ("NaN", "Off", "0"):
                pass  # Placeholder for future use. Lowpass set in _empty_info
            else:
                info["lowpass"] = float(lowpass[0])
                if lp_s:
                    # filter time constant t [secs] to Hz conversion: 1/2*pi*t
                    info["lowpass"] = 1.0 / (2 * np.pi * info["lowpass"])

        else:
            heterogeneous_lp_filter = True
            if lp_s:
                # We convert channels with disabled filters to having infinitely relaxed
                # / no filters
                lowpass = [
                    float(filt) if filt not in ("NaN", "Off", "0") else 0.0
                    for filt in lowpass
                ]
                info["lowpass"] = np.min(np.array(lowpass, dtype=np.float64))
                try:
                    # filter time constant t [secs] to Hz conversion: 1/2*pi*t
                    info["lowpass"] = 1.0 / (2 * np.pi * info["lowpass"])

                except ZeroDivisionError:
                    if len(set(lowpass)) == 1:
                        # No lowpass actually set for the weakest setting so we set
                        # lowpass to the Nyquist frequency
                        info["lowpass"] = info["sfreq"] / 2.0
                        # not actually heterogeneous in effect
                        # ... just heterogeneously disabled
                        heterogeneous_lp_filter = False
                    else:
                        # no lowpass filter is the weakest filter, but it wasn't the
                        # only filter
                        pass
            else:
                # We convert channels with disabled filters to having infinitely relaxed
                # / no filters
                lowpass = [
                    float(filt) if filt not in ("NaN", "Off", "0") else np.inf
                    for filt in lowpass
                ]
                info["lowpass"] = np.max(np.array(lowpass, dtype=np.float64))

                if np.isinf(info["lowpass"]):
                    # No lowpass actually set for the weakest setting so we set lowpass
                    # to the Nyquist frequency
                    info["lowpass"] = info["sfreq"] / 2.0
                    if len(set(lowpass)) == 1:
                        # not actually heterogeneous in effect
                        # ... just heterogeneously disabled
                        heterogeneous_lp_filter = False

            if heterogeneous_lp_filter:
                # this isn't clean FP, but then again, we only want to provide the
                # Nyquist hint when the lowpass filter was actually calculated from
                # dividing the sampling frequency by 2, so the exact/direct comparison
                # (instead of tolerance) makes sense
                if info["lowpass"] == info["sfreq"] / 2.0:
                    nyquist = ", Nyquist limit"
                else:
                    nyquist = ""
                warn(
                    "Channels contain different lowpass filters. "
                    f"Highest (weakest) filter setting ({info['lowpass']:0.2f} "
                    f"Hz{nyquist}) will be stored."
                )

    if "ch_names" in overrides:
        new_names = list(overrides["ch_names"])
        if ahdr_format and len(new_names) == nchan - 1:
            new_names.append(_AHDR_CHANNEL_NAME)
        if len(new_names) != nchan:
            raise ValueError(
                f"overrides['ch_names'] has length {len(overrides['ch_names'])} "
                f"but the file declares {nchan} channels."
            )
        name_map = dict(zip(ch_names, new_names))
        logger.info(f"Overriding ch_names {ch_names!r} -> {new_names!r}")
        ch_names = new_names
        orig_units = {name_map.get(k, k): v for k, v in orig_units.items()}
        misc_chs = {name_map.get(k, k): v for k, v in misc_chs.items()}
        misc = [name_map.get(m, m) if isinstance(m, str) else m for m in misc]

    # Creates a list of dicts of eeg channels for raw.info
    logger.info("Setting channel info structure...")
    info["chs"] = []
    for idx, ch_name in enumerate(ch_names):
        if ch_name in eog or idx in eog or idx - nchan in eog:
            kind = FIFF.FIFFV_EOG_CH
            coil_type = FIFF.FIFFV_COIL_NONE
            unit = FIFF.FIFF_UNIT_V
        elif ch_name in misc or idx in misc or idx - nchan in misc:
            kind = FIFF.FIFFV_MISC_CH
            coil_type = FIFF.FIFFV_COIL_NONE
            if ch_name in misc_chs:
                unit = misc_chs[ch_name]
            else:
                unit = FIFF.FIFF_UNIT_NONE
        elif ch_name == "STI 014":
            kind = FIFF.FIFFV_STIM_CH
            coil_type = FIFF.FIFFV_COIL_NONE
            unit = FIFF.FIFF_UNIT_NONE
        else:
            kind = FIFF.FIFFV_EEG_CH
            coil_type = FIFF.FIFFV_COIL_EEG
            unit = FIFF.FIFF_UNIT_V
        info["chs"].append(
            dict(
                ch_name=ch_name,
                coil_type=coil_type,
                kind=kind,
                logno=idx + 1,
                scanno=idx + 1,
                cal=cals[idx],
                range=ranges[idx],
                loc=np.full(12, np.nan),
                unit=unit,
                unit_mul=FIFF.FIFF_UNITM_NONE,
                coord_frame=FIFF.FIFFV_COORD_HEAD,
            )
        )

    info._unlocked = False
    info._update_redundant()
    return (info, data_fname, fmt, order, n_samples, mrk_fname, montage, orig_units)


@fill_doc_static("brainvision_overrides", "preload", "verbose")
def read_raw_brainvision(
    vhdr_fname: Path | str,
    eog: list | tuple = ("HEOGL", "HEOGR", "VEOGb"),
    misc: list | tuple | Literal["auto"] = "auto",
    scale: float = 1.0,
    ignore_marker_types: bool = False,
    overrides: dict | None = None,
    preload: bool | str = False,
    verbose: bool | str | int | None = None,
) -> RawBrainVision:
    """Reader for Brain Vision EEG file.

    Parameters
    ----------
    vhdr_fname : path-like
        Path to the EEG header file.
    eog : list of (int | str) | tuple of (int | str)
        Names of channels or list of indices that should be designated EOG channels.
        Values should correspond to the header file Default is ``('HEOGL', 'HEOGR',
        'VEOGb')``.
    misc : list of (int | str) | tuple of (int | str) | ``'auto'``
        Names of channels or list of indices that should be designated MISC channels.
        Values should correspond to the electrodes in the header file. If ``'auto'``,
        units in header file are used for inferring misc channels. Default is
        ``'auto'``.
    scale : float
        The scaling factor for EEG data. Unless specified otherwise by header file,
        units are in microvolts. Default scale factor is 1.
    ignore_marker_types : bool
        If ``True``, ignore marker types and only use marker descriptions. Default is
        ``False``.

        .. versionadded:: 1.8
    overrides : dict | None
        Optional overrides for values parsed from the ``.vhdr`` header. Used to
        read non-spec-compliant files where the header contradicts the actual
        layout. ``None`` (default) keeps stock behavior. Recognized keys:

        ``"data_fname"`` (path-like)
            Replaces ``[Common Infos] DataFile=``. Relative paths resolve against
            the directory of ``vhdr_fname``.
        ``"marker_fname"`` (path-like or ``False``)
            Replaces ``[Common Infos] MarkerFile=``. ``False`` skips annotation
            reading.
        ``"n_channels"`` (int)
            Replaces ``[Common Infos] NumberOfChannels``. For ``.ahdr`` files,
            this is the user-facing count.
        ``"sfreq"`` (float)
            Overrides the sampling frequency.
        ``"ch_names"`` (list[str])
            Replaces names from ``[Channel Infos]``. Length must equal
            ``n_channels`` (for ``.ahdr`` files, ``n_channels - 1`` is also
            accepted; the synthetic AHDR name is appended automatically).
        ``"units_fallback"`` (str, e.g. ``"µV"``)
            Recovers an incomplete ``[Channel Infos]`` section by filling missing
            entries with ``resolution=1.0`` and this unit; missing names become
            ``"Ch<N>"``.
        ``"data_orientation"`` (``"MULTIPLEXED"`` | ``"VECTORIZED"``)
            Replaces ``[Common Infos] DataOrientation=``.
        ``"data_format"`` (``"BINARY"`` | ``"ASCII"``)
            Replaces ``[Common Infos] DataFormat=``.
        ``"binary_format"`` (``"INT_16"`` | ``"INT_32"`` | ``"IEEE_FLOAT_32"``)
            Replaces ``[Binary Infos] BinaryFormat=``. Only consulted when the
            effective ``DataFormat`` is ``"BINARY"``.

        Each applied override is logged at INFO level. Unknown keys raise
        ``ValueError``.

        .. versionadded:: 1.13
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
    raw : instance of RawBrainVision
        A Raw object containing BrainVision data. See :class:`mne.io.Raw` for
        documentation of attributes and methods.

    See Also
    --------
    mne.io.Raw : Documentation of attributes and methods of RawBrainVision.

    Notes
    -----
    If the BrainVision header file contains impedance measurements, these may be
    accessed using ``raw.impedances`` after reading using this function. However, this
    attribute will NOT be available after a save and re-load of the data. That is, it is
    only available when reading data directly from the BrainVision header file.

    BrainVision markers consist of a type and a description (in addition to other fields
    like onset and duration). In contrast, annotations in MNE only have a description.
    Therefore, a BrainVision marker of type "Stimulus" and description "S  1" will be
    converted to an annotation "Stimulus/S  1" by default. If you want to ignore the
    type and instead only use the description, set ``ignore_marker_types=True``, which
    will convert the same marker to an annotation "S  1".

    The first marker in a BrainVision file is usually a "New Segment" marker, which
    contains the recording time. This time is stored in the ``info['meas_date']``
    attribute of the returned object and is not converted to an annotation.
    """
    return RawBrainVision(
        vhdr_fname=vhdr_fname,
        eog=eog,
        misc=misc,
        scale=scale,
        ignore_marker_types=ignore_marker_types,
        overrides=overrides,
        preload=preload,
        verbose=verbose,
    )


_BV_EVENT_IO_OFFSETS = {
    "Event/": 0,
    "Stimulus/S": 0,
    "Response/R": 1000,
    "Optic/O": 2000,
}
_OTHER_ACCEPTED_MARKERS = {"New Segment/": 99999, "SyncStatus/Sync On": 99998}
_OTHER_OFFSET = 10001  # where to start "unknown" event_ids
_AHDR_CHANNEL_NAME = "AHDR_CHANNEL"


class _BVEventParser(_DefaultEventParser):
    """Parse standard brainvision events, accounting for non-standard ones."""

    def __call__(self, description):  # ty: ignore[incompatible-method-override]  # intentional
        """Parse BrainVision event codes (like `Stimulus/S 11`) to ints."""
        offsets = _BV_EVENT_IO_OFFSETS

        maybe_digit = description[-3:].strip()
        kind = description[:-3]
        if maybe_digit.isdigit() and kind in offsets:
            code = int(maybe_digit) + offsets[kind]
        elif description in _OTHER_ACCEPTED_MARKERS:
            code = _OTHER_ACCEPTED_MARKERS[description]
        else:
            code = super().__call__(description, offset=_OTHER_OFFSET)
        return code


def _check_bv_annot(descriptions):
    markers_basename = set([dd.rstrip("0123456789 ") for dd in descriptions])
    bv_markers = set(_BV_EVENT_IO_OFFSETS.keys()).union(
        set(_OTHER_ACCEPTED_MARKERS.keys())
    )
    return len(markers_basename - bv_markers) == 0


def _parse_impedance(settings, recording_date=None):
    """Parse impedances from the header file.

    Parameters
    ----------
    settings : list
        The header settings lines from the VHDR/AHDR file.
    recording_date : datetime.datetime | None
        The date of the recording as extracted from the VMRK/AMRK file.

    Returns
    -------
    impedances : dict
        A dictionary of all electrodes and their impedances.
    """
    ranges = _parse_impedance_ranges(settings)
    impedance_setting_lines = [
        i for i in settings if i.startswith("Impedance [") and i.endswith(" :")
    ]
    impedances = dict()
    if len(impedance_setting_lines) > 0:
        idx = settings.index(impedance_setting_lines[0])
        impedance_setting = impedance_setting_lines[0].split()
        impedance_unit = impedance_setting[1].lstrip("[").rstrip("]")
        impedance_time = None

        # If we have a recording date, we can update it with the time of impedance
        # measurement
        if recording_date is not None:
            meas_time = [int(i) for i in impedance_setting[3].split(":")]
            impedance_time = recording_date.replace(
                hour=meas_time[0],
                minute=meas_time[1],
                second=meas_time[2],
                microsecond=0,
            )
        for setting in settings[idx + 1 :]:
            # Parse channel impedances until we find a line that doesn't start with a
            # channel name and optional +/- polarity for passive elecs
            match = re.match(r"[ a-zA-Z0-9_+-]+:", setting)
            if match:
                channel_name = match.group().rstrip(":")
                channel_imp_line = setting.split()
                imp_as_number = re.findall(r"[-+]?\d*\.\d+|\d+", channel_imp_line[-1])
                channel_impedance = dict(
                    imp=float(imp_as_number[0]) if imp_as_number else np.nan,
                    imp_unit=impedance_unit,
                )
                if impedance_time is not None:
                    channel_impedance.update({"imp_meas_time": impedance_time})

                if channel_name == "Ref" and "Reference" in ranges:
                    channel_impedance.update(ranges["Reference"])
                elif channel_name == "Gnd" and "Ground" in ranges:
                    channel_impedance.update(ranges["Ground"])
                elif "Data" in ranges:
                    channel_impedance.update(ranges["Data"])
                impedances[channel_name] = channel_impedance
            else:
                break
    return impedances


def _parse_impedance_ranges(settings):
    """Parse the selected electrode impedance ranges from the header.

    Parameters
    ----------
    settings : list
        The header settings lines from the VHDR/AHDR file.

    Returns
    -------
    electrode_imp_ranges : dict
        A dictionary of impedance ranges for each type of electrode.
    """
    impedance_ranges = [
        item for item in settings if "Selected Impedance Measurement Range" in item
    ]
    electrode_imp_ranges = dict()
    if impedance_ranges:
        if len(impedance_ranges) == 1:
            img_range = impedance_ranges[0].split()
            for electrode_type in ["Data", "Reference", "Ground"]:
                electrode_imp_ranges[electrode_type] = {
                    "imp_lower_bound": float(img_range[-4]),
                    "imp_upper_bound": float(img_range[-2]),
                    "imp_range_unit": img_range[-1],
                }
        else:
            for electrode_range in impedance_ranges:
                electrode_range = electrode_range.split()
                electrode_imp_ranges[electrode_range[0]] = {
                    "imp_lower_bound": float(electrode_range[6]),
                    "imp_upper_bound": float(electrode_range[8]),
                    "imp_range_unit": electrode_range[9],
                }
    return electrode_imp_ranges
