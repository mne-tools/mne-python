# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.


import numpy as np

from ..._fiff.constants import FIFF
from ..._fiff.pick import _picks_to_idx
from ...annotations import Annotations, _adjust_onset_meas_date
from ...epochs import BaseEpochs
from ...evoked import Evoked
from ...io import BaseRaw
from ...utils import (
    _check_option,
    _validate_type,
    logger,
    verbose_static,
    warn,
)
from ..artifact_detection import _annotations_from_mask
from .calibration import Calibration
from .utils import _check_calibration


@verbose_static()
def find_blinks(
    inst,
    *,
    chs_src=None,
    method="dropout",
    dropout_value=None,
    description="BAD_blink",
    chs_dest=None,
    verbose=None,
):
    """Find blinks in eye-tracking data and create corresponding annotations.

    Parameters
    ----------
    inst : instance of Raw
        The data instance to use for finding blinks. Must contain pupil channels.
    chs_src : list | None
        A list of channel names that will be used to find blinks. None (default) will
        result in selecting all channels of type ``pupil``. See Notes for more
        information.
    method : str
        Which method to use to find blinks in ``inst``. Currently the only supported
        method is ``'dropout'`` (default), which uses the value specified via
        ``dropout_value`` to identify blinks.
    dropout_value : float | None
        Which value in the data denotes a dropout. In Eyelink data, this is ``0``,
        whereas for other eye-tracking data this may be ``np.nan``, or something else.
        Defaults to None, which sets the ``dropout_value`` to ``np.nan``.
    description : str
        Which description to use for the blink annotations. Defaults to ``'BAD_blink'``.
    chs_dest : list | str | None
        Which channels to associate the blink annotations with. None (default)
        associates each blink annotation with the source channels (``chs_src``) it was
        detected from. Passing ``'all'`` associates the annotations with all channels in
        ``inst``. Alternatively, a list of channel names can be passed (e.g., EEG
        channels, for subsequent ocular artifact cleaning).
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    Returns
    -------
    annot : instance of Annotations
        The annotations object containing blink annotations. It is not attached to
        ``inst``; use :meth:`raw.set_annotations <mne.io.Raw.set_annotations>` to do so.

    Notes
    -----
    If multiple channels are used to find blinks in ``inst``, resulting overlapping
    blink annotations are always merged over all channels. That is, if a left and a
    right pupil channel would be used for blink detection, and each on their own would
    produce overlapping blink annotations with onsets ``[1.5, 1.6]`` and durations
    ``[0.2, 0.3]``, respectively, then passing both channels into this function will
    result in a single blink annotation with onset ``1.5`` and duration ``0.4``.
    Note that this corresponds to the minimum onset and the maximum offset between
    the two annotations.

    .. versionadded:: 1.13
    """
    _validate_type(inst, BaseRaw, "inst")
    _check_option("method", method, ("dropout",))

    if chs_src is None:
        picks = [
            idx
            for idx, ch_type in enumerate(inst.get_channel_types())
            if ch_type == "pupil"
        ]
        if not picks:
            raise ValueError(
                "No pupil channels found in inst; pass chs_src to specify the "
                "channels to find blinks in."
            )
    else:
        picks = _picks_to_idx(inst.info, chs_src)
    src_names = [inst.ch_names[pick] for pick in picks]

    data, times = inst.get_data(picks=picks, return_times=True)
    if dropout_value is None:
        dropout_value = np.nan
    if np.isnan(dropout_value):
        mask = np.isnan(data)
    else:
        mask = data == dropout_value
    # union over source channels: merges blinks that overlap across channels
    mask = mask.any(axis=0)

    annot = _annotations_from_mask(
        times, mask, description, orig_time=inst.info["meas_date"]
    )

    if chs_dest is None:
        dest = src_names
    elif isinstance(chs_dest, str) and chs_dest == "all":
        dest = []  # an empty per-annotation entry associates with all channels
    else:
        dest = [inst.ch_names[pick] for pick in _picks_to_idx(inst.info, chs_dest)]

    annot = Annotations(
        annot.onset,
        annot.duration,
        description,
        ch_names=[dest] * len(annot),
        orig_time=inst.info["meas_date"],
    )
    _adjust_onset_meas_date(annot, inst)
    logger.info("Found %d blink(s).", len(annot))
    return annot

def reject_excess_blink_trials(inst, trial_onset_marker=None, trial_offset_marker=None, blink_annots=['blink'], blink_cutoff=0.5, verbose=False):
    """Reject trials where more than a given proportion of trial length is missing eye movement data.

    Parameters
    ----------
    inst : instance of Raw or Epochs
        Raw or epoched eyetracking data
    trial_onset_marker : str
        Annotations marking start of each trial, not needed for Epoched data
    trial_offset_marker : str
        Annotations marking end of each trial, not needed for Epoched data
    blink_annots : list(str)
        Annotations that identify periods of missing data
    blink_cutoff : float
        Trial rejection criterion, trials with this much proportion of data marked as blink or NAN will be dropped
    verbose : bool
        Whether to output a summary of rejected trials. Summary should include total number of rejected trials and their indices for manual checks

    Returns
    -------
    inst : same type as the input data
    """
    assert (('ypos_left' | 'ypos_right') & ('pupil_left' | 'pupil_right')) in inst.ch_names, r'Eye tracking channels not found in file!'
    assert not any(np.isin('BAD_blink', inst.annotations.description)), r'WARNING: Interpolate blinks first to prevent overlapping BAD_blink and BAD_NAN sections'

    # If instance is unepoched raw file, find onset and offset marker for each trial, iterate through trials and calculate proportion of missing data
    if isinstance(inst, mne.io.Raw):
        # This part may come out as computationally inefficient, it's designed more to accomodate later customised Epoching with variable length trials
        # Feel free to critique and change this, or get rid of it if running this function on Epoched data makes more sense - Cathaway 20261210
        
        assert (isinstance(trial_onset_marker, str) & isinstance(trial_offset_marker, str))
        
        blinks_all = inst.annotations[np.isin(inst.annotations.description,blink_annots)]
        start_mask, end_mask = (inst.annotations.description == trial_onset_marker), (inst.annotations.description == trial_offset_marker)
        trial_onsets, trial_ends = inst.annotations.onset[start_mask], inst.annotations.onset[end_mask]
        
        exclusion_annotation = []
        for i, (t_start, t_end) in enumerate(zip(trial_onsets, trial_ends)): 
            # Iterate through each trial window, search for blinks
            # Note some BAD_blink windows may extend beyond trial boundary, need to exclude them
            blink_duration = sum(max(0, (min(t_end, (blink['onset']+blink['duration'])) - max(t_start, blink['onset']))) for blink in blinks_all)
            blink_percentage = blink_duration/(t_end - t_start)
            if (blink_percentage > blink_cutoff):
                # Add annotation to mark trial for exclusion during Epoching, since 'BAD_' prefix for blinks are stripped after interpolation
                exclusion_annot = mne.Annotations(onset=trial_onsets, duration=(trial_ends - trial_onsets), 
                                                    description='BAD_missing_data',
                                                    orig_time=inst.annotations.orig_time)
                exclusion_annotation.append(exclusion_annot)
        inst.annotations.append(exclusion_annotation)

    elif isinstance(inst, mne.Epochs):
        # Iterate through each trial and calculate missing data percentage
        all_annotations = inst.get_annotations_per_epoch(with_extras=False) # All trials in the same file
        # I'm not 100% sure if with_extras = False - some blinks/NANs may extend beyond epochs but we still need to count the portion within trial - Cathaway 20261210
		exclusion_annotation = []
		blinks_per_epoch = [[t for t in annots if t[2] in blink_annots] for annots in epoch_annotations]
		for trial_idx, (onset, duration, _) in enumerate(blinks_per_epoch):
			blink_duration += max(0, on + dur - max(on, end))
			blink_percentage = blink_duration/(inst[trial_idx].tmax - inst[trial_idx].tmin)
			if blink_percentage > blink_cutoff:
				inst.drop(inst[trial_idx])
				exclusion_annotation.append(trial_idx)
	if verbose:
		print(f'Found {len(exclusion_annotation)} trials with >{blink_cutoff*100}% missing data')
		del exclusion_annotation
	return inst
    
# specific function to set eyetrack channels
def set_channel_types_eyetrack(inst, mapping):
    """Define sensor type for eyetrack channels.

    This function can set all eye tracking specific information:
    channel type, unit, eye (and x/y component; only for gaze channels)

    Supported channel types:
    ``'eyegaze'`` and ``'pupil'``

    Supported units:
    ``'au'``, ``'px'``, ``'deg'``, ``'rad'`` (for eyegaze)
    ``'au'``, ``'mm'``, ``'m'`` (for pupil)

    Parameters
    ----------
    inst : instance of Raw, Epochs, or Evoked
        The data instance.
    mapping : dict
        A dictionary mapping a channel to a list/tuple including
        channel type, unit, eye, [and x/y component] (all as str),  e.g.,
        ``{'l_x': ('eyegaze', 'deg', 'left', 'x')}`` or
        ``{'r_pupil': ('pupil', 'au', 'right')}``.

    Returns
    -------
    inst : same type as the input data
        The instance, modified in place.

    Notes
    -----
    ``inst.set_channel_types()`` to ``'eyegaze'`` or ``'pupil'``
    works as well, but cannot correctly set unit, eye and x/y component.

    Data will be stored in SI units:
    if your data comes in ``deg`` (visual angle) it will be converted to
    ``rad``, if it is in ``mm`` it will be converted to ``m``.
    """
    ch_names = inst.info["ch_names"]

    # allowed
    valid_types = ["eyegaze", "pupil"]  # ch_type
    valid_units = {
        "px": ["px", "pixel"],
        "rad": ["rad", "radian", "radians"],
        "deg": ["deg", "degree", "degrees"],
        "m": ["m", "meter", "meters"],
        "mm": ["mm", "millimeter", "millimeters"],
        "au": [None, "none", "au", "arbitrary"],
    }
    valid_units["all"] = [item for sublist in valid_units.values() for item in sublist]
    valid_eye = {"l": ["left", "l"], "r": ["right", "r"]}
    valid_eye["all"] = [item for sublist in valid_eye.values() for item in sublist]
    valid_xy = {"x": ["x", "h", "horizontal"], "y": ["y", "v", "vertical"]}
    valid_xy["all"] = [item for sublist in valid_xy.values() for item in sublist]

    # loop over channels
    for ch_name, ch_desc in mapping.items():
        if ch_name not in ch_names:
            raise ValueError(f"This channel name ({ch_name}) doesn't exist in info.")
        c_ind = ch_names.index(ch_name)

        # set ch_type and unit
        ch_type = ch_desc[0].lower()
        if ch_type not in valid_types:
            raise ValueError(
                f"ch_type must be one of {valid_types}. Got '{ch_type}' instead."
            )
        if ch_type == "eyegaze":
            coil_type = FIFF.FIFFV_COIL_EYETRACK_POS
        elif ch_type == "pupil":
            coil_type = FIFF.FIFFV_COIL_EYETRACK_PUPIL
        inst.info["chs"][c_ind]["coil_type"] = coil_type
        inst.info["chs"][c_ind]["kind"] = FIFF.FIFFV_EYETRACK_CH

        ch_unit = None if (ch_desc[1] is None) else ch_desc[1].lower()
        if ch_unit not in valid_units["all"]:
            raise ValueError(
                "unit must be one of {}. Got '{}' instead.".format(
                    valid_units["all"], ch_unit
                )
            )
        if ch_unit in valid_units["px"]:
            unit_new = FIFF.FIFF_UNIT_PX
        elif ch_unit in valid_units["rad"]:
            unit_new = FIFF.FIFF_UNIT_RAD
        elif ch_unit in valid_units["deg"]:  # convert deg to rad (SI)
            inst = inst.apply_function(_convert_deg_to_rad, picks=ch_name)
            unit_new = FIFF.FIFF_UNIT_RAD
        elif ch_unit in valid_units["m"]:
            unit_new = FIFF.FIFF_UNIT_M
        elif ch_unit in valid_units["mm"]:  # convert mm to m (SI)
            inst = inst.apply_function(_convert_mm_to_m, picks=ch_name)
            unit_new = FIFF.FIFF_UNIT_M
        elif ch_unit in valid_units["au"]:
            unit_new = FIFF.FIFF_UNIT_NONE
        inst.info["chs"][c_ind]["unit"] = unit_new

        # set eye (and x/y-component)
        loc = np.full(12, np.nan)

        ch_eye = ch_desc[2].lower()
        if ch_eye not in valid_eye["all"]:
            raise ValueError(
                "eye must be one of {}. Got '{}' instead.".format(
                    valid_eye["all"], ch_eye
                )
            )
        if ch_eye in valid_eye["l"]:
            loc[3] = -1
        elif ch_eye in valid_eye["r"]:
            loc[3] = 1

        if ch_type == "eyegaze":
            ch_xy = ch_desc[3].lower()
            if ch_xy not in valid_xy["all"]:
                raise ValueError(
                    "x/y must be one of {}. Got '{}' instead.".format(
                        valid_xy["all"], ch_xy
                    )
                )
            if ch_xy in valid_xy["x"]:
                loc[4] = -1
            elif ch_xy in valid_xy["y"]:
                loc[4] = 1

        inst.info["chs"][c_ind]["loc"] = loc

    return inst


def _convert_mm_to_m(array):
    return array * 0.001


def _convert_deg_to_rad(array):
    return array * np.pi / 180.0


@verbose_static()
def convert_units(inst, calibration, to="radians", *, verbose=None):
    """Convert Eyegaze data from pixels to radians of visual angle or vice versa.

    .. warning::
        Currently, depending on the units (pixels or radians), eyegaze channels may not
        be reported correctly in visualization functions like :meth:`mne.io.Raw.plot`.
        They will be shown  correctly in :func:`mne.viz.eyetracking.plot_gaze`.
        See :gh:`11879` for more information.

    .. Important::
       There are important considerations to keep in mind when using this function,
       see the Notes section below.

    Parameters
    ----------
    inst : instance of Raw, Epochs, or Evoked
        The Raw, Epochs, or Evoked instance with eyegaze channels.
    calibration : Calibration
        Instance of  Calibration, containing information about the screen size
        (in meters), viewing distance (in meters), and the screen resolution
        (in pixels).
    to : str
        Must be either ``"radians"`` or ``"pixels"``, indicating the desired unit.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    Returns
    -------
    inst : same type as the input data
        The Raw, Epochs, or Evoked instance, modified in place.

    Notes
    -----
    There are at least two important considerations to keep in mind when using this
    function:

    1. Converting between on-screen pixels and visual angle is not a linear
       transformation. If the visual angle subtends less than approximately ``.44``
       radians (``25`` degrees), the conversion could be considered to be approximately
       linear. However, as the visual angle increases, the conversion becomes
       increasingly non-linear. This may lead to unexpected results after converting
       between pixels and visual angle.

    * This function assumes that the head is fixed in place and aligned with the center
      of the screen, such that gaze to the center of the screen results in a visual
      angle of ``0`` radians.

    .. versionadded:: 1.7
    """
    _validate_type(inst, (BaseRaw, BaseEpochs, Evoked), "inst")
    _validate_type(calibration, Calibration, "calibration")
    _check_option("to", to, ("radians", "pixels"))
    _check_calibration(calibration)

    # get screen parameters
    screen_size = calibration["screen_size"]
    screen_resolution = calibration["screen_resolution"]
    dist = calibration["screen_distance"]

    # loop through channels and convert units
    converted_chs = []
    for ch_dict in inst.info["chs"]:
        if ch_dict["coil_type"] != FIFF.FIFFV_COIL_EYETRACK_POS:
            continue
        unit = ch_dict["unit"]
        name = ch_dict["ch_name"]

        if ch_dict["loc"][4] == -1:  # x-coordinate
            size = screen_size[0]
            res = screen_resolution[0]
        elif ch_dict["loc"][4] == 1:  # y-coordinate
            size = screen_size[1]
            res = screen_resolution[1]
        else:
            raise ValueError(
                f"loc array not set properly for channel '{name}'. Index 4 should"
                f"  be -1 or 1, but got {ch_dict['loc'][4]}"
            )
        # check unit, convert, and set new unit
        if to == "radians":
            if unit != FIFF.FIFF_UNIT_PX:
                raise ValueError(
                    f"Data must be in pixels in order to convert to radians."
                    f" Got {unit} for {name}"
                )
            inst.apply_function(_pix_to_rad, picks=name, size=size, res=res, dist=dist)
            ch_dict["unit"] = FIFF.FIFF_UNIT_RAD
        elif to == "pixels":
            if unit != FIFF.FIFF_UNIT_RAD:
                raise ValueError(
                    f"Data must be in radians in order to convert to pixels."
                    f" Got {unit} for {name}"
                )
            inst.apply_function(_rad_to_pix, picks=name, size=size, res=res, dist=dist)
            ch_dict["unit"] = FIFF.FIFF_UNIT_PX
        converted_chs.append(name)
    if converted_chs:
        logger.info(f"Converted {converted_chs} to {to}.")
        if to == "radians":
            # check if any values are greaater than .44 radians
            # (25 degrees) and warn user
            data = inst.get_data(picks=converted_chs)
            if np.any(np.abs(data) > 0.52):
                warn(
                    "Some visual angle values subtend greater than .52 radians "
                    "(30 degrees), meaning that the conversion between pixels "
                    "and visual angle may be very non-linear. Take caution when "
                    "interpreting these values. Max visual angle value in data:"
                    f" {np.nanmax(data):0.2f} radians.",
                    UserWarning,
                )
    else:
        warn("Could not find any eyegaze channels. Doing nothing.", UserWarning)
    return inst


def _pix_to_rad(data, size, res, dist):
    """Convert pixel coordinates to radians of visual angle.

    Parameters
    ----------
    data : array-like, shape (n_samples,)
        A vector of pixel coordinates.
    size : float
        The width or height of the screen, in meters.
    res : int
        The screen resolution in pixels, along the x or y axis.
    dist : float
        The viewing distance from the screen, in meters.

    Returns
    -------
    rad : ndarray, shape (n_samples)
        the data in radians.
    """
    # Center the data so that 0 radians will be the center of the screen
    data -= res / 2
    # How many meters is the pixel width or height
    px_size = size / res
    # Convert to radians
    return np.arctan((data * px_size) / dist)


def _rad_to_pix(data, size, res, dist):
    """Convert radians of visual angle to pixel coordinates.

    See the parameters section of _pix_to_rad for more information.

    Returns
    -------
    pix : ndarray, shape (n_samples)
        the data in pixels.
    """
    # How many meters is the pixel width or height
    px_size = size / res
    # 1. calculate length of opposite side of triangle (in meters)
    # 2. convert meters to pixel coordinates
    # 3. add half of screen resolution to uncenter the pixel data (0,0 is top left)
    return np.tan(data) * dist / px_size + res / 2
