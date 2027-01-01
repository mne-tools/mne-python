"""Functions to plot epochs data."""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

from collections import Counter
from copy import deepcopy

import numpy as np

from .._fiff.meas_info import create_info
from .._fiff.pick import (
    _DATA_CH_TYPES_SPLIT,
    _VALID_CHANNEL_TYPES,
    _picks_to_idx,
)
from ..defaults import _handle_default
from ..utils import (
    _check_option,
    fill_doc_static,
    legacy,
    logger,
    verbose_static,
    warn,
)
from ..utils.spectrum import _split_psd_kwargs
from .raw import _setup_channel_selections
from .utils import (
    DraggableColorbar,
    _check_cov,
    _compute_scalings,
    _get_channel_plotting_order,
    _handle_decim,
    _handle_precompute,
    _make_combine_callable,
    _make_event_color_dict,
    _normalize_annotation_colors,
    _set_title_multiple_electrodes,
    _set_window_title,
    _setup_cmap,
    _setup_vmin_vmax,
    _validate_type,
    plt_show,
)


@fill_doc_static("picks_good_data", "combine_plot_epochs_image")
def plot_epochs_image(
    epochs,
    picks=None,
    sigma=0.0,
    vmin=None,
    vmax=None,
    colorbar=True,
    order=None,
    show=True,
    units=None,
    scalings=None,
    cmap=None,
    fig=None,
    axes=None,
    overlay_times=None,
    combine=None,
    group_by=None,
    evoked=True,
    ts_args=None,
    title=None,
    clear=False,
):
    """Plot Event Related Potential / Fields image.

    Parameters
    ----------
    epochs : instance of Epochs
        The epochs.
    picks : str | array-like | slice | None
        Channels to include. Slices and lists of integers will be interpreted as
        channel indices. In lists, channel *type* strings (e.g., ``['meg',
        'eeg']``) will pick channels of those types, channel *name* strings (e.g.,
        ``['MEG0111', 'MEG2623']`` will pick the given channels. Can also be the
        string values ``'all'`` to pick all channels, or ``'data'`` to pick
        :term:`data channels`. None (default) will pick good data channels. Note
        that channels in ``info['bads']`` *will be included* if their names or
        indices are explicitly provided.
        ``picks`` interacts with ``group_by`` and ``combine`` to determine the
        number of figures generated; see Notes.
    sigma : float
        The standard deviation of a Gaussian smoothing window applied along
        the epochs axis of the image. If 0, no smoothing is applied.
        Defaults to 0.
    vmin : None | float | callable
        The min value in the image (and the ER[P/F]). The unit is µV for
        EEG channels, fT for magnetometers and fT/cm for gradiometers.
        If vmin is None and multiple plots are returned, the limit is
        equalized within channel types.
        Hint: to specify the lower limit of the data, use
        ``vmin=lambda data: data.min()``.
    vmax : None | float | callable
        The max value in the image (and the ER[P/F]). The unit is µV for
        EEG channels, fT for magnetometers and fT/cm for gradiometers.
        If vmin is None and multiple plots are returned, the limit is
        equalized within channel types.
    colorbar : bool
        Display or not a colorbar.
    order : None | array of int | callable
        If not ``None``, order is used to reorder the epochs along the y-axis
        of the image. If it is an array of :class:`int`, its length should
        match the number of good epochs. If it is a callable it should accept
        two positional parameters (``times`` and ``data``, where
        ``data.shape == (len(good_epochs), len(times))``) and return an
        :class:`array <numpy.ndarray>` of indices that will sort ``data`` along
        its first axis.
    show : bool
        Show figure if True.
    units : dict | None
        The units of the channel types used for axes labels. If None,
        defaults to ``units=dict(eeg='µV', grad='fT/cm', mag='fT')``.
    scalings : dict | None
        The scalings of the channel types to be applied for plotting.
        If None, defaults to ``scalings=dict(eeg=1e6, grad=1e13, mag=1e15,
        eog=1e6)``.
    cmap : None | colormap | (colormap, bool) | 'interactive'
        Colormap. If tuple, the first value indicates the colormap to use and
        the second value is a boolean defining interactivity. In interactive
        mode the colors are adjustable by clicking and dragging the colorbar
        with left and right mouse button. Left mouse button moves the scale up
        and down and right mouse button adjusts the range. Hitting space bar
        resets the scale. Up and down arrows can be used to change the
        colormap. If 'interactive', translates to ('RdBu_r', True).
        If None, "RdBu_r" is used, unless the data is all positive, in which
        case "Reds" is used.
    fig : Figure | None
        :class:`~matplotlib.figure.Figure` instance to draw the image to.
        Figure must contain the correct number of axes for drawing the epochs
        image, the evoked response, and a colorbar (depending on values of
        ``evoked`` and ``colorbar``). If ``None`` a new figure is created.
        Defaults to ``None``.
    axes : list of Axes | dict of list of Axes | None
        List of :class:`~matplotlib.axes.Axes` objects in which to draw the
        image, evoked response, and colorbar (in that order). Length of list
        must be 1, 2, or 3 (depending on values of ``colorbar`` and ``evoked``
        parameters). If a :class:`dict`, each entry must be a list of Axes
        objects with the same constraints as above. If both ``axes`` and
        ``group_by`` are dicts, their keys must match. Providing non-``None``
        values for both ``fig`` and ``axes``  results in an error. Defaults to
        ``None``.
    overlay_times : array_like, shape (n_epochs,) | None
        Times (in seconds) at which to draw a line on the corresponding row of
        the image (e.g., a reaction time associated with each epoch). Note that
        ``overlay_times`` should be ordered to correspond with the
        :class:`~mne.Epochs` object (i.e., ``overlay_times[0]`` corresponds to
        ``epochs[0]``, etc).
    combine : 'mean' | 'median' | 'std' | 'gfp' | callable | None
        How to aggregate across channels.
        If ``None``, channels are combined by
        computing GFP/RMS, unless ``group_by`` is also ``None`` and ``picks`` is a
        list of specific channels (not channel types), in which case no combining
        is performed and each channel gets its own figure. If a string,
        ``"mean"`` uses :func:`numpy.mean`, ``"median"`` computes the `marginal
        median <https://en.wikipedia.org/wiki/Median#Marginal_median>`__,
        ``"std"`` uses :func:`numpy.std`, and ``"gfp"`` computes global field power
        for EEG channels and RMS amplitude for MEG channels.
        If :func:`callable`, it must operate on an :class:`array <numpy.ndarray>`
        of shape ``(n_epochs, n_channels, n_times)`` and return an array of shape
        ``(n_epochs, n_times)``. For example::

            combine = lambda data: np.median(data, axis=1)

        See Notes for further details. Defaults to ``None``.
    group_by : None | dict
        Specifies which channels are aggregated into a single figure, with
        aggregation method determined by the ``combine`` parameter. If not
        ``None``, one :class:`~matplotlib.figure.Figure` is made per dict
        entry; the dict key will be used as the figure title and the dict
        values must be lists of picks (either channel names or integer indices
        of ``epochs.ch_names``). For example::

            group_by=dict(Left_ROI=[1, 2, 3, 4], Right_ROI=[5, 6, 7, 8])

        Note that within a dict entry all channels must have the same type.
        ``group_by`` interacts with ``picks`` and ``combine`` to determine the
        number of figures generated; see Notes. Defaults to ``None``.
    evoked : bool
        Draw the ER[P/F] below the image or not.
    ts_args : None | dict
        Arguments passed to a call to `~mne.viz.plot_compare_evokeds` to style
        the evoked plot below the image. Defaults to an empty dictionary,
        meaning `~mne.viz.plot_compare_evokeds` will be called with default
        parameters.
    title : None | str
        If :class:`str`, will be plotted as figure title. Otherwise, the
        title will indicate channel(s) or channel type being plotted. Defaults
        to ``None``.
    clear : bool
        Whether to clear the axes before plotting (if ``fig`` or ``axes`` are
        provided). Defaults to ``False``.

    Returns
    -------
    figs : list of Figure
        One figure per channel, channel type, or group, depending on values of
        ``picks``, ``group_by``, and ``combine``. See Notes.

    Notes
    -----
    You can control how channels are aggregated into one figure or plotted in
    separate figures through a combination of the ``picks``, ``group_by``, and
    ``combine`` parameters. If ``group_by`` is a :class:`dict`, the result is
    one :class:`~matplotlib.figure.Figure` per dictionary key (for any valid
    values of ``picks`` and ``combine``). If ``group_by`` is ``None``, the
    number and content of the figures generated depends on the values of
    ``picks`` and ``combine``, as summarized in this table:

    .. cssclass:: table-bordered
    .. rst-class:: midvalign

    +----------+----------------------------+------------+-------------------+
    | group_by | picks                      | combine    | result            |
    +==========+============================+============+===================+
    |          | None, int, list of int,    | None,      |                   |
    | dict     | ch_name, list of ch_names, | string, or | 1 figure per      |
    |          | ch_type, list of ch_types  | callable   | dict key          |
    +----------+----------------------------+------------+-------------------+
    |          | None,                      | None,      |                   |
    |          | ch_type,                   | string, or | 1 figure per      |
    |          | list of ch_types           | callable   | ch_type           |
    | None     +----------------------------+------------+-------------------+
    |          | int,                       | None       | 1 figure per pick |
    |          | ch_name,                   +------------+-------------------+
    |          | list of int,               | string or  | 1 figure          |
    |          | list of ch_names           | callable   |                   |
    +----------+----------------------------+------------+-------------------+
    """
    from scipy.ndimage import gaussian_filter1d

    from ..epochs import EpochsArray

    _validate_type(group_by, (dict, None), "group_by")

    units = _handle_default("units", units)
    scalings = _handle_default("scalings", scalings)
    if set(units) != set(scalings):
        raise ValueError("Scalings and units must have the same keys.")

    # is picks a channel type (or None)?
    picks, picked_types = _picks_to_idx(epochs.info, picks, return_kind=True)
    ch_types = epochs.info.get_channel_types(picks)

    # `combine` defaults to 'gfp' unless picks are specific channels and
    # there was no group_by passed
    combine_given = combine is not None
    if combine is None and (group_by is not None or picked_types):
        combine = "gfp"
    # convert `combine` into callable (if None or str)
    combine_func = _make_combine_callable(combine)

    # handle ts_args (params for the evoked time series)
    ts_args = dict() if ts_args is None else ts_args
    manual_ylims = "ylim" in ts_args
    if combine is not None:
        ts_args["show_sensors"] = False
    vlines = [0] if (epochs.times[0] < 0 < epochs.times[-1]) else []
    ts_defaults = dict(
        colors={"cond": "k"},
        title="",
        show=False,
        truncate_yaxis=False,
        truncate_xaxis=False,
        vlines=vlines,
        legend=False,
    )
    ts_defaults.update(**ts_args)
    ts_args = ts_defaults.copy()

    # construct a group_by dict if one wasn't supplied
    if group_by is None:
        if picked_types:
            # one fig per ch_type
            group_by = {
                ch_type: picks[np.array(ch_types) == ch_type]
                for ch_type in set(ch_types)
                if ch_type in _DATA_CH_TYPES_SPLIT + ("ref_meg",)
            }
        elif combine is None:
            # one fig per pick
            group_by = {epochs.ch_names[pick]: [pick] for pick in picks}
        else:
            # one fig to rule them all
            ch_names = np.array(epochs.ch_names)[picks].tolist()
            key = _set_title_multiple_electrodes(None, combine, ch_names)
            group_by = {key: picks}
    else:
        group_by = deepcopy(group_by)
    # check for heterogeneous sensor type combinations / "combining" 1 channel
    for this_group, these_picks in group_by.items():
        this_ch_type = np.array(ch_types)[np.isin(picks, these_picks)]
        if len(set(this_ch_type)) > 1:
            types = ", ".join(set(this_ch_type))
            raise ValueError(
                f'Cannot combine sensors of different types; "{this_group}" contains '
                f"types {types}."
            )
        # now we know they're all the same type...
        group_by[this_group] = dict(
            picks=these_picks, ch_type=this_ch_type[0], title=title
        )

        # are they trying to combine a single channel?
        if len(these_picks) < 2 and combine_given:
            warn(
                f'Only one channel in group "{this_group}"; cannot combine by method '
                f'"{combine}".'
            )

    # check for compatible `fig` / `axes`; instantiate figs if needed; add
    # fig(s) and axes into group_by
    needs_colorbar = colorbar and (axes is not None or fig is not None)
    group_by = _validate_fig_and_axes(
        fig, axes, group_by, evoked, colorbar=needs_colorbar, clear=clear
    )
    del fig, axes, needs_colorbar, clear

    # prepare images in advance to get consistent vmin/vmax.
    # At the same time, create a subsetted epochs object for each group
    data = epochs._get_data(on_empty="raise")
    vmin_vmax = {ch_type: dict(images=list(), norm=list()) for ch_type in set(ch_types)}
    for this_group, this_group_dict in group_by.items():
        these_picks = this_group_dict["picks"]
        this_ch_type = this_group_dict["ch_type"]
        this_ch_info = [epochs.info["chs"][n] for n in these_picks]
        these_ch_names = np.array(epochs.info["ch_names"])[these_picks]
        this_data = data[:, these_picks]
        # create subsetted epochs object
        this_info = create_info(
            sfreq=epochs.info["sfreq"],
            ch_names=list(these_ch_names),
            ch_types=[this_ch_type] * len(these_picks),
        )
        with this_info._unlock():
            this_info["chs"] = this_ch_info
        this_epochs = EpochsArray(this_data, this_info, tmin=epochs.times[0])
        # apply scalings (only to image, not epochs object), combine channels
        this_image = combine_func(this_data * scalings[this_ch_type])
        # handle `order`. NB: this can potentially yield different orderings
        # in each figure!
        this_image, _overlay_times = _order_epochs(
            this_image, epochs.times, order, overlay_times
        )
        this_norm = np.all(this_image > 0)
        # apply smoothing
        if sigma > 0.0:
            this_image = gaussian_filter1d(
                this_image, sigma=sigma, axis=0, mode="nearest"
            )
        # update the group_by and vmin_vmax dicts
        group_by[this_group].update(
            image=this_image, epochs=this_epochs, norm=this_norm
        )
        vmin_vmax[this_ch_type]["images"].append(this_image)
        vmin_vmax[this_ch_type]["norm"].append(this_norm)

    # compute overall vmin/vmax for images
    for ch_type, this_vmin_vmax_dict in vmin_vmax.items():
        image_list = this_vmin_vmax_dict["images"]
        image_stack = np.stack(image_list)
        norm = all(this_vmin_vmax_dict["norm"])
        vmin_vmax[ch_type] = _setup_vmin_vmax(image_stack, vmin, vmax, norm)
    del image_stack, vmin, vmax

    # prepare to plot
    auto_ylims = {ch_type: [0.0, 0.0] for ch_type in set(ch_types)}

    # plot
    for this_group, this_group_dict in group_by.items():
        this_ch_type = this_group_dict["ch_type"]
        this_axes_dict = this_group_dict["axes"]
        vmin, vmax = vmin_vmax[this_ch_type]

        # plot title
        if this_group_dict["title"] is None:
            title = _handle_default("titles").get(this_group, this_group)
            if isinstance(combine, str) and len(title):
                _comb = combine.upper() if combine == "gfp" else combine
                _comb = "std. dev." if _comb == "std" else _comb
                title += f" ({_comb})"

        # plot the image
        this_fig = _plot_epochs_image(
            this_group_dict["image"],
            epochs=this_group_dict["epochs"],
            picks=picks,
            colorbar=colorbar,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            style_axes=True,
            norm=this_group_dict["norm"],
            unit=units[this_ch_type],
            ax=this_axes_dict,
            show=False,
            title=title,
            combine=combine,
            combine_given=combine_given,
            overlay_times=_overlay_times,
            evoked=evoked,
            ts_args=ts_args,
        )
        group_by[this_group].update(fig=this_fig)

        # detect ylims across figures
        if evoked and not manual_ylims:
            # ensure get_ylim works properly
            this_axes_dict["evoked"].figure.canvas.draw_idle()
            this_bot, this_top = this_axes_dict["evoked"].get_ylim()
            this_min = min(this_bot, this_top)
            this_max = max(this_bot, this_top)
            curr_min, curr_max = auto_ylims[ch_type]
            auto_ylims[this_ch_type] = [
                min(curr_min, this_min),
                max(curr_max, this_max),
            ]

    # equalize ylims across figures (does not adjust ticks)
    if evoked:
        for this_group_dict in group_by.values():
            ax = this_group_dict["axes"]["evoked"]
            ch_type = this_group_dict["ch_type"]
            if not manual_ylims:
                args = auto_ylims[ch_type]
                if "invert_y" in ts_args:
                    args = args[::-1]
                ax.set_ylim(*args)
    plt_show(show)
    # impose deterministic order of returned objects
    return_order = np.array(sorted(group_by))
    are_ch_types = np.isin(return_order, _VALID_CHANNEL_TYPES)
    if any(are_ch_types):
        return_order = np.concatenate(
            (return_order[are_ch_types], return_order[~are_ch_types])
        )
    return [group_by[group]["fig"] for group in return_order]


def _validate_fig_and_axes(fig, axes, group_by, evoked, colorbar, clear=False):
    """Check user-provided fig/axes compatibility with plot_epochs_image."""
    from matplotlib.pyplot import Axes, figure, subplot2grid

    n_axes = 1 + int(evoked) + int(colorbar)
    ax_names = ("image", "evoked", "colorbar")
    ax_names = np.array(ax_names)[np.where([True, evoked, colorbar])]
    prefix = f"Since evoked={evoked} and colorbar={colorbar}, "

    # got both fig and axes
    if fig is not None and axes is not None:
        raise ValueError(
            f'At least one of "fig" or "axes" must be None; got fig={fig}, axes={axes}.'
        )

    # got fig=None and axes=None: make fig(s) and axes
    if fig is None and axes is None:
        axes = dict()
        colspan = 9 if colorbar else 10
        rowspan = 2 if evoked else 3
        shape = (3, 10)
        for this_group in group_by:
            this_fig = figure(layout="constrained")
            _set_window_title(this_fig, this_group)
            subplot2grid(shape, (0, 0), colspan=colspan, rowspan=rowspan, fig=this_fig)
            if evoked:
                subplot2grid(shape, (2, 0), colspan=colspan, rowspan=1, fig=this_fig)
            if colorbar:
                subplot2grid(shape, (0, 9), colspan=1, rowspan=rowspan, fig=this_fig)
            axes[this_group] = this_fig.axes

    # got a Figure instance
    if fig is not None:
        # If we're re-plotting into a fig made by a previous call to
        # `plot_image`, be forgiving of presence/absence of sensor inset axis.
        if len(fig.axes) not in (n_axes, n_axes + 1):
            raise ValueError(
                f'{prefix}"fig" must contain {n_axes} axes, got {len(fig.axes)}.'
            )
        if len(list(group_by)) != 1:
            raise ValueError(
                'When "fig" is not None, "group_by" can only '
                "have one group (got {}: {}).".format(
                    len(group_by), ", ".join(group_by)
                )
            )
        key = list(group_by)[0]
        if clear:  # necessary if re-plotting into previous figure
            _ = [ax.clear() for ax in fig.axes]
            if len(fig.axes) > n_axes:  # get rid of sensor inset
                fig.axes[-1].remove()
            _set_window_title(fig, key)
        axes = {key: fig.axes}

    # got an Axes instance, be forgiving (if evoked and colorbar are False)
    if isinstance(axes, Axes):
        axes = [axes]

    # got an ndarray; be forgiving
    if isinstance(axes, np.ndarray):
        axes = axes.ravel().tolist()

    # got a list of axes, make it a dict
    if isinstance(axes, list):
        if len(axes) != n_axes:
            raise ValueError(
                f'{prefix}"axes" must be length {n_axes}, got {len(axes)}.'
            )
        # for list of axes to work, must be only one group
        if len(list(group_by)) != 1:
            raise ValueError(
                "When axes is a list, can only plot one group "
                "(got {} groups: {}).".format(len(group_by), ", ".join(group_by))
            )
        key = list(group_by)[0]
        axes = {key: axes}

    # got a dict of lists of axes, make it dict of dicts
    if isinstance(axes, dict):
        # in theory a user could pass a dict of axes but *NOT* pass a group_by
        # dict, but that is forbidden in the docstring so it shouldn't happen.
        # The next test could fail in that case because we've constructed a
        # group_by dict and the user won't have known what keys we chose.
        if set(axes) != set(group_by):
            raise ValueError(
                f'If "axes" is a dict its keys ({list(axes)}) must match the keys in '
                f'"group_by" ({list(group_by)}).'
            )
        for this_group, this_axes_list in axes.items():
            if len(this_axes_list) != n_axes:
                raise ValueError(
                    f'{prefix}each value in "axes" must be a list of {n_axes} axes, got'
                    f" {len(this_axes_list)}."
                )
            # NB: next line assumes all axes in each list are in same figure
            group_by[this_group]["fig"] = this_axes_list[0].get_figure()
            group_by[this_group]["axes"] = {
                key: axis for key, axis in zip(ax_names, this_axes_list)
            }
    return group_by


def _order_epochs(data, times, order=None, overlay_times=None):
    """Sort epochs image data (2D). Helper for plot_epochs_image."""
    n_epochs = len(data)

    if overlay_times is not None:
        if len(overlay_times) != n_epochs:
            raise ValueError(
                f"size of overlay_times parameter ({len(overlay_times)}) does "
                f"not match the number of epochs ({n_epochs})."
            )
        overlay_times = np.array(overlay_times)
        times_min = np.min(overlay_times)
        times_max = np.max(overlay_times)
        if (times_min < times[0]) or (times_max > times[-1]):
            warn(
                "Some values in overlay_times fall outside of the epochs "
                f"time interval (between {times[0]} s and {times[-1]} s)"
            )

    if callable(order):
        order = order(times, data)

    if order is not None:
        if len(order) != n_epochs:
            raise ValueError(
                f"If order is a {type(order).__name__}, its "
                f"length ({len(order)}) must match the length of "
                f"the data ({n_epochs})."
            )
        order = np.array(order)
        data = data[order]
        if overlay_times is not None:
            overlay_times = overlay_times[order]

    return data, overlay_times


def _plot_epochs_image(
    image,
    style_axes=True,
    epochs=None,
    picks=None,
    vmin=None,
    vmax=None,
    colorbar=False,
    show=False,
    unit=None,
    cmap=None,
    ax=None,
    overlay_times=None,
    title=None,
    evoked=False,
    ts_args=None,
    combine=None,
    combine_given=False,
    norm=False,
):
    """Plot epochs image. Helper function for plot_epochs_image."""
    from matplotlib.ticker import AutoLocator

    if cmap is None:
        cmap = "Reds" if norm else "RdBu_r"

    tmin = epochs.times[0]
    tmax = epochs.times[-1]

    ax_im = ax["image"]
    # draw the image
    cmap = _setup_cmap(cmap, norm=norm)
    n_epochs = len(image)
    extent = [tmin, tmax, 0, n_epochs]
    im = ax_im.imshow(
        image,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap[0],
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=extent,
    )

    # optional things
    if style_axes:
        ax_im.set_title(title)
        ax_im.set_ylabel("Epochs")
        if not evoked:
            ax_im.set_xlabel("Time (s)")
        ax_im.axis("auto")
        ax_im.axis("tight")
        ax_im.axvline(0, color="k", linewidth=1, linestyle="--")

    if overlay_times is not None:
        ax_im.plot(overlay_times, 0.5 + np.arange(n_epochs), "k", linewidth=2)
        ax_im.set_xlim(tmin, tmax)
    # draw the evoked
    if evoked:
        from .evoked import plot_compare_evokeds

        pass_combine = combine if combine_given else None
        _picks = [0] if len(picks) == 1 else None  # prevent applying GFP
        plot_compare_evokeds(
            {"cond": list(epochs.iter_evoked(copy=False))},
            picks=_picks,
            axes=ax["evoked"],
            combine=pass_combine,
            **ts_args,
        )
        ax["evoked"].set_xlim(tmin, tmax)
        ax["evoked"].lines[0].set_clip_on(True)
        ax["evoked"].collections[0].set_clip_on(True)
        ax["evoked"].sharex(ax_im)
        # fix the axes for proper updating during interactivity
        loc = ax_im.xaxis.get_major_locator()
        ax["evoked"].xaxis.set_major_locator(loc)
        ax["evoked"].yaxis.set_major_locator(AutoLocator())

    fig = ax_im.get_figure()

    # draw the colorbar
    if colorbar:
        if "colorbar" in ax:  # axes supplied by user
            cax = ax["colorbar"]
            this_colorbar = cax.figure.colorbar(im, cax=cax)
            this_colorbar.ax.set_ylabel(unit, rotation=270, labelpad=12)
        else:  # we created them
            this_colorbar = fig.colorbar(im, ax=ax_im)
            this_colorbar.ax.set_title(unit)
        if cmap[1]:
            ax_im.CB = DraggableColorbar(
                this_colorbar, im, kind="epochs_image", ch_type=unit
            )

    # finish
    plt_show(show, fig=fig)
    return fig


def plot_drop_log(
    drop_log,
    threshold=0,
    n_max_plot=20,
    subject=None,
    color="lightgray",
    width=0.8,
    ignore=("IGNORED",),
    show=True,
):
    """Show the channel stats based on a drop_log from Epochs.

    Parameters
    ----------
    drop_log : list of list
        Epoch drop log from Epochs.drop_log.
    threshold : float
        The percentage threshold to use to decide whether or not to
        plot. Default is zero (always plot).
    n_max_plot : int
        Maximum number of channels to show stats for.
    subject : str | None
        The subject name to use in the title of the plot. If ``None``, do not
        display a subject name.

        .. versionchanged:: 0.23
           Added support for ``None``.

        .. versionchanged:: 1.0
           Defaults to ``None``.
    color : tuple | str
        Color to use for the bars.
    width : float
        Width of the bars.
    ignore : list
        The drop reasons to ignore.
    show : bool
        Show figure if True.

    Returns
    -------
    fig : instance of matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    from ..epochs import _drop_log_stats

    percent = _drop_log_stats(drop_log, ignore)
    if percent < threshold:
        logger.info(
            "Percent dropped epochs < supplied threshold; not plotting drop log."
        )
        return
    absolute = len([x for x in drop_log if len(x) if not any(y in ignore for y in x)])
    n_epochs_before_drop = len([x for x in drop_log if not any(y in ignore for y in x)])

    scores = Counter([ch for d in drop_log for ch in d if ch not in ignore])
    ch_names = np.array(list(scores.keys()))
    counts = np.array(list(scores.values()))
    # init figure, handle easy case (no drops)
    fig, ax = plt.subplots(layout="constrained")
    title = f"{absolute} of {n_epochs_before_drop} epochs removed ({percent:.1f}%)"
    if subject is not None:
        title = f"{subject}: {title}"
    ax.set_title(title)
    if len(ch_names) == 0:
        ax.text(0.5, 0.5, "No drops", ha="center", fontsize=14)
        return fig
    # count epochs that aren't fully caught by `ignore`
    n_used = sum([any(ch not in ignore for ch in d) or len(d) == 0 for d in drop_log])
    # calc plot values
    n_bars = min(n_max_plot, len(ch_names))
    x = np.arange(n_bars)
    y = 100 * counts / n_used
    order = np.flipud(np.argsort(y))
    ax.bar(x, y[order[:n_bars]], color=color, width=width, align="center")
    ax.set_xticks(x)
    ax.set_xticklabels(
        ch_names[order[:n_bars]], rotation=45, size=10, horizontalalignment="right"
    )
    ax.set_ylabel("% of epochs removed")
    ax.grid(axis="y")
    plt_show(show)
    return fig


@fill_doc_static(
    "picks_good_data",
    "scalings",
    "event_color",
    "show_scrollbars",
    "show_scalebars",
    "show_zero_line",
    "group_by_browse",
    "precompute",
    "use_opengl",
    "theme_pg",
    "overview_mode",
    "splash",
    "figure_class",
    "browser",
    "notes_2d_backend",
)
def plot_epochs(
    epochs,
    picks=None,
    scalings=None,
    n_epochs=20,
    n_channels=20,
    title=None,
    events=False,
    event_color=None,
    order=None,
    show=True,
    block=False,
    decim="auto",
    noise_cov=None,
    butterfly=False,
    show_scrollbars=True,
    show_scalebars=True,
    show_zero_line=False,
    epoch_colors=None,
    event_id=None,
    group_by="type",
    precompute=None,
    use_opengl=None,
    *,
    theme=None,
    overview_mode=None,
    splash=True,
    annotation_colors=None,
    figure_class=None,
):
    """Visualize epochs.

    Bad epochs can be marked with a left click on top of the epoch. Bad
    channels can be selected by clicking the channel name on the left side of
    the main axes. Calling this function drops all the selected bad epochs as
    well as bad epochs marked beforehand with rejection parameters.

    Parameters
    ----------
    epochs : instance of Epochs
        The epochs object.
    picks : str | array-like | slice | None
        Channels to include. Slices and lists of integers will be interpreted as
        channel indices. In lists, channel *type* strings (e.g., ``['meg',
        'eeg']``) will pick channels of those types, channel *name* strings (e.g.,
        ``['MEG0111', 'MEG2623']`` will pick the given channels. Can also be the
        string values ``'all'`` to pick all channels, or ``'data'`` to pick
        :term:`data channels`. None (default) will pick good data channels. Note
        that channels in ``info['bads']`` *will be included* if their names or
        indices are explicitly provided.
    scalings : 'auto' | dict | None
        Scaling factors for the traces. If a dictionary where any
        value is ``'auto'``, the scaling factor is set to match the 99.5th
        percentile of the respective data. If ``'auto'``, all scalings (for all
        channel types) are set to ``'auto'``. If any values are ``'auto'`` and the
        data is not preloaded, a subset up to 100 MB will be loaded. If ``None``,
        defaults to::

            dict(mag=1e-12, grad=4e-11, eeg=20e-6, eog=150e-6, ecg=5e-4,
                 emg=1e-3, ref_meg=1e-12, misc=1e-3, stim=1,
                 resp=1, chpi=1e-4, whitened=1e2)

        .. note::
            A particular scaling value ``s`` corresponds to half of the visualized
            signal range around zero (i.e. from ``0`` to ``+s`` or from ``0`` to
            ``-s``). For example, the default scaling of ``20e-6`` (20µV) for EEG
            signals means that the visualized range will be 40 µV (20 µV in the
            positive direction and 20 µV in the negative direction).
    n_epochs : int
        The number of epochs per view. Defaults to 20.
    n_channels : int
        The number of channels per view. Defaults to 20.
    title : str | None
        The title of the window. If None, the event names (from
        ``epochs.event_id``) will be displayed. Defaults to None.
    events : bool | array, shape (n_events, 3)
        Events to show with vertical bars. You can use `~mne.viz.plot_events`
        as a legend for the colors. By default, the coloring scheme is the
        same. ``True`` plots ``epochs.events``. Defaults to ``False`` (do not
        plot events). The Matplotlib browser displays event labels at the
        time-locking sample of each epoch in bold.

        .. warning::  If the epochs have been resampled, the events no longer
            align with the data.

        .. versionadded:: 0.14.0

        .. versionchanged:: 1.6
            Passing ``events=None`` was disallowed.
            The new equivalent is ``events=False``.
    event_color : color object | dict | None
        Color(s) to use for :term:`events`. To show all :term:`events` in the same
        color, pass any matplotlib-compatible color. To color events differently,
        pass a `dict` that maps event names or integer event numbers to colors
        (must include entries for *all* events, or include a "fallback" entry with
        key ``-1``). If ``None``, colors are chosen from the current Matplotlib
        color cycle.
        Defaults to ``None``.
    order : array-like of int | None
        Order in which to plot data. If the array is shorter than the number of
        channels, only the given channels are plotted. If ``None`` (default), all
        channels are plotted. If ``group_by`` is ``'position'`` or
        ``'selection'``, the ``order`` parameter is used only for selecting the
        channels to be plotted.

        .. versionadded:: 0.18.0
    show : bool
        Show figure if True. Defaults to True.
    block : bool
        Whether to halt program execution until the figure is closed.
        Useful for rejecting bad trials on the fly by clicking on an epoch.
        Defaults to False.
    decim : int | 'auto'
        Amount to decimate the data during display for speed purposes.
        You should only decimate if the data are sufficiently low-passed,
        otherwise aliasing can occur. The 'auto' mode (default) uses
        the decimation that results in a sampling rate at least three times
        larger than ``info['lowpass']`` (e.g., a 40 Hz lowpass will result in
        at least a 120 Hz displayed sample rate).

        .. versionadded:: 0.15.0
    noise_cov : instance of Covariance | str | None
        Noise covariance used to whiten the data while plotting.
        Whitened data channels are scaled by ``scalings['whitened']``,
        and their channel names are shown in italic.
        Can be a string to load a covariance from disk.
        See also :meth:`mne.Evoked.plot_white` for additional inspection
        of noise covariance properties when whitening evoked data.
        For data processed with SSS, the effective dependence between
        magnetometers and gradiometers may introduce differences in scaling,
        consider using :meth:`mne.Evoked.plot_white`.

        .. versionadded:: 0.16.0
    butterfly : bool
        Whether to directly call the butterfly view.

        .. versionadded:: 0.18.0
    show_scrollbars : bool
        Whether to show scrollbars when the plot is initialized. Can be toggled
        after initialization by pressing :kbd:`z` ("zen mode") while the plot
        window is focused. Default is ``True``.

        .. versionadded:: 0.19.0
    show_scalebars : bool
        Whether to show scale bars when the plot is initialized. Can be toggled
        after initialization by pressing :kbd:`s` while the plot window is focused.
        Default is ``True``.

        .. versionadded:: 0.24.0
    show_zero_line : bool
        Whether to show the zero line for each channel trace when the plot is
        initialized. The line always marks the true zero of the channel, even
        if the currently-visible window's mean has been subtracted for display
        (see ``remove_dc``). Can be toggled after initialization by pressing
        :kbd:`0` while the plot window is focused. Default is ``False``.

        .. versionadded:: 1.13
    epoch_colors : list of (n_epochs) list (of n_channels) | None
        Colors to use for individual epochs. If None, use default colors.
    event_id : bool | dict
        Determines to label the event markers on the plot. If ``True``, uses
        ``epochs.event_id``. If ``False``, uses integer event codes instead of IDs.
        If a ``dict`` is passed, uses its *keys* as event labels on the plot for
        entries whose *values* are integer codes for events being drawn. Ignored if
        ``events=False``.

        .. versionadded:: 0.20
    group_by : str
        How to group channels. ``'type'`` groups by channel type,
        ``'original'`` plots in the order of ch_names, ``'selection'`` uses
        Elekta's channel groupings (only works for Neuromag data),
        ``'position'`` groups the channels by the positions of the sensors.
        ``'selection'`` and ``'position'`` modes allow custom selections by
        using a lasso selector on the topomap. In butterfly mode, ``'type'``
        and ``'original'`` group the channels by type, whereas ``'selection'``
        and ``'position'`` use regional grouping. ``'type'`` and ``'original'``
        modes are ignored when ``order`` is not ``None``. Defaults to ``'type'``.
    precompute : bool | str
        Whether to load all data (not just the visible portion) into RAM and
        apply preprocessing (e.g., projectors) to the full data array in a separate
        processor thread, instead of window-by-window during scrolling. The default
        None uses the ``MNE_BROWSER_PRECOMPUTE`` variable, which defaults to
        ``'auto'``. ``'auto'`` compares available RAM space to the expected size of
        the precomputed data, and precomputes only if enough RAM is available.
        This is only used with the Qt backend.

        .. versionadded:: 0.24
        .. versionchanged:: 1.0
           Support for the ``MNE_BROWSER_PRECOMPUTE`` config variable.
    use_opengl : bool | None
        Whether to use OpenGL when rendering the plot (requires ``pyopengl``).
        May increase performance, but effect is dependent on system CPU and
        graphics hardware. Only works if using the Qt backend. Default is
        None, which will use False unless the user configuration variable
        ``MNE_BROWSER_USE_OPENGL`` is set to ``'true'``,
        see :func:`mne.set_config`.

        .. versionadded:: 0.24
    theme : str | path-like
        Can be "auto", "light", or "dark" or a path-like to a
        custom stylesheet. For Dark-Mode and automatic Dark-Mode-Detection,
        `qdarkstyle <https://github.com/ColinDuquesnoy/QDarkStyleSheet>`__ and
        `darkdetect <https://github.com/albertosottile/darkdetect>`__,
        respectively, are required.
        If None (default), the config option MNE_BROWSER_THEME will be used,
        defaulting to "auto" if it's not found.

        For the ``"matplotlib"`` backend, only ``"light"``, ``"dark"``, and
        ``"auto"`` are supported. For the ``"qt"`` backend, a path-like to a
        custom stylesheet is also accepted.

        .. versionadded:: 1.0
    overview_mode : str | None
        Can be "channels", "empty", or "hidden" to set the overview bar mode
        for the ``'qt'`` backend. If None (default), the config option
        ``MNE_BROWSER_OVERVIEW_MODE`` will be used, defaulting to "channels"
        if it's not found.

        .. versionadded:: 1.1
    splash : bool
        If True (default), a splash screen is shown during the application
        startup. Only applicable to the ``qt`` backend.

        .. versionadded:: 1.6
    annotation_colors : dict | None
        A dictionary mapping annotation description strings to colors. Use this to
        override the default color assigned to specific annotation types (e.g.,
        ``dict(bad_segment='orange')``). Colors can be any valid Matplotlib color
        specification. Keys that do not match any annotation description in the data
        will trigger a warning. If ``None`` (default), automatic colors are used.

        .. versionadded:: 1.12.1
    figure_class : class
        The backend specific ``MNEBrowseFigure`` class to use. This is typically
        used to pass a subclass in order to customize the plot. This parameter
        requires cooperation from the backend, and is currently only supported by
        the ``matplotlib`` backend.

        .. versionadded:: 1.13

    Returns
    -------
    fig : matplotlib.figure.Figure | mne_qt_browser.figure.MNEQtBrowser
        Browser instance.

    Notes
    -----
    The arrow keys (up/down/left/right) can be used to navigate between
    channels and epochs and the scaling can be adjusted with - and + (or =)
    keys, but this depends on the backend matplotlib is configured to use
    (e.g., mpl.use(``TkAgg``) should work). Full screen mode can be toggled
    with f11 key. The amount of epochs and channels per view can be adjusted
    with home/end and page down/page up keys. ``h`` key plots a histogram of
    peak-to-peak values along with the used rejection thresholds. Butterfly
    plot can be toggled with ``b`` key. Left mouse click adds a vertical line
    to the plot. Click 'help' button at bottom left corner of the plotter to
    view all the options.

    MNE-Python provides two different backends for browsing plots (i.e.,
    :meth:`raw.plot()<mne.io.Raw.plot>`, :meth:`epochs.plot()<mne.Epochs.plot>`,
    and :meth:`ica.plot_sources()<mne.preprocessing.ICA.plot_sources>`). One is
    based on :mod:`matplotlib`, and the other is based on
    :doc:`PyQtGraph<pyqtgraph:index>`. You can set the backend temporarily with the
    context manager :func:`mne.viz.use_browser_backend`, you can set it for the
    duration of a Python session using :func:`mne.viz.set_browser_backend`, and you
    can set the default for your computer via
    :func:`mne.set_config('MNE_BROWSER_BACKEND', 'matplotlib')<mne.set_config>`
    (or ``'qt'``).

    .. note:: For the PyQtGraph backend to run in IPython with ``block=False``
              you must run the magic command ``%gui qt5`` first.
    .. note:: To report issues with the PyQtGraph backend, please use the
              `issues <https://github.com/mne-tools/mne-qt-browser/issues>`_
              of ``mne-qt-browser``.

    .. versionadded:: 0.10.0
    """
    from ._figure import _get_browser

    epochs._handle_empty("raise", "plot")
    epochs.drop_bad()
    info = epochs.info.copy()
    sfreq = info["sfreq"]
    projs = info["projs"]
    projs_on = np.full_like(projs, epochs.proj, dtype=bool)
    if not epochs.proj:
        with info._unlock():
            info["projs"] = list()

    # handle defaults / check arg validity
    color = _handle_default("color", None)
    scalings = _compute_scalings(scalings, epochs)
    scalings = _handle_default("scalings_plot_raw", scalings)
    if scalings["whitened"] == "auto":
        scalings["whitened"] = 1.0
    units = _handle_default("units", None)
    unit_scalings = _handle_default("scalings", None)
    decim, picks_data = _handle_decim(epochs.info.copy(), decim, None)
    noise_cov = _check_cov(noise_cov, epochs.info)
    _check_option("group_by", group_by, ("selection", "position", "original", "type"))
    # handle event labels
    _validate_type(event_id, (bool, dict, None), "event_id")
    if not event_id:  # False or None
        event_id = dict()
    else:
        # make our own copy of the dict
        event_id = dict() if event_id is True else event_id.copy()  # to dict
        # Passed-in event_id should take precedence, i.e., not replace existing
        # keys *or* repeat existing values. For example, if epochs.event_id has
        # a=1 and passed-in event_id has f=1, the second takes precedence.
        event_values = set(event_id.values())
        event_id.update(
            (k, v)
            for k, v in epochs.event_id.items()
            if k not in event_id and v not in event_values
        )
    event_id_rev = {v: k for k, v in event_id.items()}
    # validate epoch_colors
    _validate_type(epoch_colors, (list, None), "epoch_colors")
    if epoch_colors is not None:
        if len(epoch_colors) != len(epochs.events):
            msg = (
                "epoch_colors must have length equal to the number of "
                f"epochs ({len(epochs)}); got length {len(epoch_colors)}."
            )
            raise ValueError(msg)
        for ix, this_colors in enumerate(epoch_colors):
            _validate_type(this_colors, list, f"epoch_colors[{ix}]")
            if len(this_colors) != len(epochs.ch_names):
                msg = (
                    f"epoch colors for epoch {ix} has length "
                    f"{len(this_colors)}, expected {len(epochs.ch_names)}."
                )
                raise ValueError(msg)

    # handle time dimension
    n_epochs = min(n_epochs, len(epochs))
    n_times = len(epochs) * len(epochs.times)
    duration = n_epochs * len(epochs.times) / sfreq
    # NB: this includes start and end of data:
    boundary_times = np.arange(len(epochs) + 1) * len(epochs.times) / sfreq

    # events
    _validate_type(events, (bool, np.ndarray), "events")
    if events is False:
        event_nums = None
        event_times = None
        event_is_time_locked = None
    else:  # True or ndarray
        if events is True:  # use epochs.events
            events = epochs.events
        event_nums = events[:, 2]
        event_samps = events[:, 0]
        epoch_n_samps = len(epochs.times)
        # handle overlapping epochs (each event may show up in multiple places)
        n_before = epochs.time_as_index(0)[0]
        boundaries = epochs.events[:, [0]] + np.array(
            [-n_before, epoch_n_samps - n_before]
        )
        in_bounds = np.logical_and(
            boundaries[:, [0]] <= event_samps, event_samps < boundaries[:, [1]]
        )
        event_ixs = [np.nonzero(a)[0] for a in in_bounds.T]
        warned = False
        event_times = list()
        event_numbers = list()
        event_is_time_locked = list()
        for samp, num, _ixs in zip(event_samps, event_nums, event_ixs):
            relevant_epoch_events = epochs.events[:, 0][_ixs]
            if len(relevant_epoch_events) > 1 and not warned:
                logger.info(
                    "You seem to have overlapping epochs. Some event "
                    "lines may be duplicated in the plot."
                )
                warned = True
            offsets = samp - relevant_epoch_events + epochs.time_as_index(0)
            this_event_times = (_ixs * epoch_n_samps + offsets) / sfreq
            event_times.extend(this_event_times)
            event_numbers.extend([num] * len(_ixs))
            # Event IDs may have changed when combining conditions.
            event_is_time_locked.extend(samp == relevant_epoch_events)
        event_nums = np.array(event_numbers)
        event_times = np.array(event_times)
        event_is_time_locked = np.array(event_is_time_locked, dtype=bool)

    event_color_dict = _make_event_color_dict(event_color, events, event_id)

    # determine trace order
    picks = _picks_to_idx(info, picks)
    n_channels = min(n_channels, len(picks))
    ch_names = np.array(epochs.ch_names)
    ch_types = np.array(epochs.get_channel_types())
    order = _get_channel_plotting_order(order, ch_types, picks)
    selections = None
    if group_by in ("selection", "position"):
        selections = _setup_channel_selections(epochs, group_by, order)
        order = np.concatenate(list(selections.values()))
        default_selection = list(selections)[0]
        n_channels = len(selections[default_selection])

    # generate window title
    if title is None:
        title = epochs._get_name(count="total", sep="•", ms=None)
        if title is None or len(title) == 0:
            title = "Epochs"
    elif not isinstance(title, str):
        raise TypeError(f"title must be None or a string, got a {type(title)}")

    precompute = _handle_precompute(precompute)

    # handle annotation_colors
    if annotation_colors is not None:
        annotation_colors = _normalize_annotation_colors(
            annotation_colors, epochs.annotations
        )

    params = dict(
        inst=epochs,
        info=info,
        n_epochs=n_epochs,
        # channels and channel order
        ch_names=ch_names,
        ch_types=ch_types,
        ch_order=order,
        picks=order[:n_channels],
        n_channels=n_channels,
        picks_data=picks_data,
        group_by=group_by,
        ch_selections=selections,
        # time
        t_start=0,
        duration=duration,
        n_times=n_times,
        first_time=0,
        time_format="float",
        decim=decim,
        boundary_times=boundary_times,
        # events
        event_id_rev=event_id_rev,
        event_color_dict=event_color_dict,
        event_nums=event_nums,
        event_times=event_times,
        event_is_time_locked=event_is_time_locked,
        # preprocessing
        projs=projs,
        projs_on=projs_on,
        apply_proj=epochs.proj,
        remove_dc=True,
        filter_coefs=None,
        filter_bounds=None,
        noise_cov=noise_cov,
        use_noise_cov=noise_cov is not None,
        # scalings
        scalings=scalings,
        units=units,
        unit_scalings=unit_scalings,
        # colors
        ch_color_bad="lightgray",
        ch_color_dict=color,
        epoch_color_bad=(1, 0, 0),
        epoch_colors=epoch_colors,
        annotation_colors=annotation_colors,
        # display
        butterfly=butterfly,
        clipping=None,
        scrollbars_visible=show_scrollbars,
        scalebars_visible=show_scalebars,
        zero_line_visible=show_zero_line,
        window_title=title,
        xlabel="Epoch number",
        # pyqtgraph-specific
        precompute=precompute,
        use_opengl=use_opengl,
        theme=theme,
        overview_mode=overview_mode,
        splash=splash,
        figure_class=figure_class,
    )

    fig = _get_browser(show=show, block=block, **params)

    return fig


@legacy(alt="Epochs.compute_psd().plot()")
@verbose_static(
    "fmin_fmax_psd",
    "tmin_tmax_psd",
    "proj_psd",
    "normalization",
    "picks_good_data_noref",
    "ax_plot_psd",
    "color_plot_psd",
    "xscale_plot_psd",
    "area_mode_plot_psd",
    "area_alpha_plot_psd",
    "dB_plot_psd",
    "estimate_plot_psd",
    "show",
    "n_jobs",
    "average_plot_psd",
    "line_alpha_plot_psd",
    "spatial_colors_psd",
    "sphere_topomap_auto",
    "notes_plot_*_psd_func",
)
def plot_epochs_psd(
    epochs,
    fmin=0,
    fmax=np.inf,
    tmin=None,
    tmax=None,
    proj=False,
    bandwidth=None,
    adaptive=False,
    low_bias=True,
    normalization="length",
    picks=None,
    ax=None,
    color="black",
    xscale="linear",
    area_mode="std",
    area_alpha=0.33,
    dB=True,
    estimate="power",
    show=True,
    n_jobs=None,
    average=False,
    line_alpha=None,
    spatial_colors=True,
    sphere=None,
    exclude="bads",
    verbose=None,
):
    """Plot power or amplitude spectra.

    Separate plots are drawn for each channel type. When the data have been
    processed with a bandpass, lowpass or highpass filter, dashed lines (╎)
    indicate the boundaries of the filter. The line noise frequency is also
    indicated with a dashed line (⋮). If ``average=False``, the plot will
    be interactive, and click-dragging on the spectrum will generate a
    scalp topography plot for the chosen frequency range in a new figure.

    Parameters
    ----------
    epochs : instance of Epochs
        The epochs object.
    fmin, fmax : float
        The lower- and upper-bound on frequencies of interest. Default is
        ``fmin=0, fmax=np.inf`` (spans all frequencies present in the data).
    tmin, tmax : float | None
        First and last times to include, in seconds. ``None`` uses the first or
        last time present in the data. Default is ``tmin=None, tmax=None`` (all
        times).
    proj : bool
        Whether to apply SSP projection vectors before spectral estimation.
        Default is ``False``.
    bandwidth : float
        The bandwidth of the multi taper windowing function in Hz. The default
        value is a window half-bandwidth of 4.
    adaptive : bool
        Use adaptive weights to combine the tapered spectra into PSD
        (slow, use n_jobs >> 1 to speed up computation).
    low_bias : bool
        Only use tapers with more than 90% spectral concentration within
        bandwidth.
    normalization : 'full' | 'length'
        Normalization strategy. If "full", the PSD will be normalized by the
        sampling rate as well as the length of the signal (as in
        :ref:`Nitime <nitime:users-guide>`). Default is ``'length'``.
    picks : str | array-like | slice | None
        Channels to include. Slices and lists of integers will be interpreted as
        channel indices. In lists, channel *type* strings (e.g., ``['meg',
        'eeg']``) will pick channels of those types, channel *name* strings (e.g.,
        ``['MEG0111', 'MEG2623']`` will pick the given channels. Can also be the
        string values ``'all'`` to pick all channels, or ``'data'`` to pick
        :term:`data channels`. None (default) will pick good data channels
        (excluding reference MEG channels). Note that channels in ``info['bads']``
        *will be included* if their names or indices are explicitly provided.
    ax : instance of Axes | list of Axes | None
        The axes to plot into. If ``None``, a new :class:`~matplotlib.figure.Figure`
        will be created with the correct number of axes. If
        :class:`~matplotlib.axes.Axes` are provided (either as a single instance or
        a :class:`list` of axes), the number of axes provided must
        match the number of channel types present in
        the object. Default is ``None``.
    color : str | tuple
        A matplotlib-compatible color to use. Has no effect when
        spatial_colors=True.
    xscale : 'linear' | 'log'
        Scale of the frequency axis. Default is ``'linear'``.
    area_mode : str | None
        Mode for plotting area. If 'std', the mean +/- 1 STD (across channels)
        will be plotted. If 'range', the min and max (across channels) will be
        plotted. Bad channels will be excluded from these calculations.
        If None, no area will be plotted. If average=False, no area is plotted.
    area_alpha : float
        Alpha for the area.
    dB : bool
        Plot power spectral density (PSD) in units (dB/Hz) if ``dB=True`` and
        ``estimate='power'``. Plot PSD in units (amplitude**2/Hz) if ``dB=False``
        and ``estimate='power'``. Plot amplitude spectral density (ASD) in units
        (amplitude/sqrt(Hz)) if ``dB=False`` and ``estimate='amplitude'``. Plot ASD
        in units (dB/sqrt(Hz)) if ``dB=True`` and ``estimate='amplitude'``.
    estimate : str, {'power', 'amplitude'}
        Can be "power" for power spectral density (PSD; default), "amplitude" for
        amplitude spectrum density (ASD).
    show : bool
        Show the figure if ``True``. When shown, blocking follows
        :func:`matplotlib.pyplot.show`: the call blocks until the window is closed
        unless Matplotlib's interactive mode is on (enabled with
        :func:`matplotlib.pyplot.ion` or IPython's ``%%matplotlib`` magic command),
        in which case it returns immediately. Interactive mode is off by default, so
        a plain script or REPL blocks. Pass ``show=False`` to build several figures
        and display them together with a single :func:`matplotlib.pyplot.show` call.
    n_jobs : int | None
        The number of jobs to run in parallel. If ``-1``, it is set
        to the number of CPU cores. Requires the :mod:`joblib` package.
        ``None`` (default) is a marker for 'unset' that will be interpreted
        as ``n_jobs=1`` (sequential execution) unless the call is performed under
        a :class:`joblib:joblib.parallel_config` context manager that sets another
        value for ``n_jobs``.
    average : bool
        If False, the PSDs of all channels is displayed. No averaging
        is done and parameters area_mode and area_alpha are ignored. When
        False, it is possible to paint an area (hold left mouse button and
        drag) to plot a topomap.
    line_alpha : float | None
        Alpha for the PSD line. Can be None (default) to use 1.0 when
        ``average=True`` and 0.1 when ``average=False``.
    spatial_colors : bool
        Whether to color spectrum lines by channel location. Ignored if
        ``average=True``.
    sphere : float | array-like of float | instance of ConductorModel | {"auto", "cardinal", "eeg", "extra", "hpi", "eeglab"} | list of str | None
        The sphere parameters to use for the head outline.
        Can be array-like of shape (4,) to give the X/Y/Z origin and radius in
        meters, or a single float to give just the radius (origin assumed 0, 0, 0).
        Can also be an instance of a spherical :class:`~mne.bem.ConductorModel` to
        use the origin and radius from that object.
        Can also be a ``str``, in which case:

        - ``'auto'``: the sphere is fit to external digitization points first, and
          to external + EEG digitization points if the former fails.

        - ``'eeglab'``: the head circle is defined by EEG electrodes ``'Fpz'``,
          ``'Oz'``, ``'T7'``, and ``'T8'`` (if ``'Fpz'`` is not present, it will be
          approximated from the coordinates of ``'Oz'``).

          - ``'extra'``: the sphere is fit to external digitization points.

          - ``'eeg'``: the sphere is fit to EEG digitization points.

          - ``'cardinal'``: the sphere is fit to cardinal digitization points.

          - ``'hpi'``: the sphere is fit to HPI coil digitization points.

        Can also be a list of ``str``, in which case the sphere is fit to the
        specified digitization points, which can be any combination of ``'extra'``,
        ``'eeg'``, ``'cardinal'``, and ``'hpi'``, as specified above.
        ``None`` (the default) will look for an existing head outline in the
        ``.info`` dictionary and use that. If no outline is present, it is
        equivalent to ``'auto'`` when enough extra digitization points are
        available, and ``(0, 0, 0, 0.095)`` otherwise.

        .. versionadded:: 0.20
        .. versionchanged:: 1.1 Added ``'eeglab'`` option.
        .. versionchanged:: 1.11 Added ``'extra'``, ``'eeg'``, ``'cardinal'``,
           ``'hpi'`` and list of ``str`` options.
    exclude : list of str | 'bads'
        Channels names to exclude from being shown. If 'bads', the bad channels
        are excluded. Pass an empty list to plot all channels (including
        channels marked "bad", if any).

        .. versionadded:: 0.24.0
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    Returns
    -------
    fig : instance of Figure
        Figure with frequency spectra of the data channels.

    Notes
    -----
    This function exists to support legacy code; for new code the preferred
    idiom is ``inst.compute_psd().plot()`` (where ``inst`` is an instance
    of :class:`~mne.io.Raw`, :class:`~mne.Epochs`, or :class:`~mne.Evoked`).
    """  # noqa: E501
    from ..time_frequency import Spectrum

    init_kw, plot_kw = _split_psd_kwargs(plot_fun=Spectrum.plot)
    return epochs.compute_psd(**init_kw).plot(**plot_kw)
