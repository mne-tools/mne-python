"""Functions to plot ICA specific data (besides topographies)."""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import warnings

import numpy as np

from .._fiff.meas_info import create_info
from .._fiff.pick import _picks_to_idx, pick_types
from .._fiff.proj import _has_eeg_average_ref_proj
from ..defaults import DEFAULTS, _handle_default
from ..utils import (
    _check_option,
    _validate_type,
    fill_doc_static,
    verbose_static,
    warn,
)
from .epochs import plot_epochs_image
from .evoked import _plot_lines
from .topomap import _plot_ica_topomap
from .utils import (
    _check_time_unit,
    _compute_scalings,
    _convert_psds,
    _get_cmap,
    _get_plot_ch_type,
    _handle_precompute,
    _make_event_color_dict,
    plt_show,
)


@fill_doc_static(
    "picks_ica",
    "show_scrollbars",
    "time_format",
    "precompute",
    "use_opengl",
    "theme_pg",
    "overview_mode",
    "splash",
    "browser",
    "notes_2d_backend",
)
def plot_ica_sources(
    ica,
    inst,
    picks=None,
    start=None,
    stop=None,
    n_components=None,
    title=None,
    show=True,
    block=False,
    show_first_samp=False,
    show_scrollbars=True,
    time_format="float",
    precompute=None,
    use_opengl=None,
    *,
    annotation_regex=".*",
    psd_args=None,
    theme=None,
    overview_mode=None,
    splash=True,
):
    """Plot estimated latent sources given the unmixing matrix.

    Typical usecases:

    1. plot evolution of latent sources over time based on (Raw input)
    2. plot latent source around event related time windows (Epochs input)
    3. plot time-locking in ICA space (Evoked input)

    Parameters
    ----------
    ica : instance of mne.preprocessing.ICA
        The ICA solution.
    inst : instance of Raw, Epochs or Evoked
        The object to plot the sources from.
    picks : int | list of int | slice | None
        Indices of the independent components (ICs) to visualize. If an integer,
        represents the index of the IC to pick. Multiple ICs can be selected using a
        list of int or a slice. The indices are 0-indexed, so ``picks=1`` will pick
        the second IC: ``ICA001``. ``None`` will pick all independent components in
        the order fitted.
    start, stop : float | int | None
       If ``inst`` is a `~mne.io.Raw` or an `~mne.Evoked` object, the first and
       last time point (in seconds) of the data to plot. If ``inst`` is a
       `~mne.io.Raw` object, ``start=None`` and ``stop=None`` will be
       translated into ``start=0.`` and ``stop=3.``, respectively. For
       `~mne.Evoked`, ``None`` refers to the beginning and end of the evoked
       signal. If ``inst`` is an `~mne.Epochs` object, specifies the index of
       the first and last epoch to show.
    n_components : int
        Maximum number of ICA components to plot. Defaults to 20.

        .. versionadded:: 1.13
    title : str | None
        The window title. If None a default is provided.
    show : bool
        Show figure if True.
    block : bool
        Whether to halt program execution until the figure is closed.
        Useful for interactive selection of components in raw and epoch
        plotter. For evoked, this parameter has no effect. Defaults to False.
    show_first_samp : bool
        If True, show time axis relative to the ``raw.first_samp``.
    show_scrollbars : bool
        Whether to show scrollbars when the plot is initialized. Can be toggled
        after initialization by pressing :kbd:`z` ("zen mode") while the plot
        window is focused. Default is ``True``.

        .. versionadded:: 0.19.0
    time_format : 'float' | 'clock'
        Style of time labels on the horizontal axis. If ``'float'``, labels will be
        number of seconds from the start of the recording. If ``'clock'``,
        labels will show "clock time" (hours/minutes/seconds) inferred from
        ``raw.info['meas_date']``. Default is ``'float'``.

        .. versionadded:: 0.24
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
    annotation_regex : str
        A regex pattern applied to each annotation's label.
        Matching labels remain visible, non-matching labels are hidden.

        .. versionadded:: 1.11
    psd_args : dict | None
        Dictionary of arguments to pass to :meth:`~mne.Epochs.compute_psd` in
        interactive  mode. Ignored if ``inst`` is not supplied. If ``None``,
        nothing is passed. Defaults to ``None``.

        .. versionadded:: 1.9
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

    Returns
    -------
    fig : matplotlib.figure.Figure | mne_qt_browser.figure.MNEQtBrowser
        Browser instance.

    Notes
    -----
    For raw and epoch instances, it is possible to select components for
    exclusion by clicking on the line. The selected components are added to
    ``ica.exclude`` on close.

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
    from ..epochs import BaseEpochs
    from ..evoked import Evoked
    from ..io import BaseRaw

    exclude = ica.exclude
    picks = _picks_to_idx(ica.n_components_, picks, picks_on="components")

    if isinstance(inst, BaseRaw | BaseEpochs):
        fig = _plot_sources(
            ica,
            inst,
            picks,
            exclude,
            start=start,
            stop=stop,
            n_components=n_components,
            show=show,
            title=title,
            block=block,
            annotation_regex=annotation_regex,
            psd_args=psd_args,
            show_first_samp=show_first_samp,
            show_scrollbars=show_scrollbars,
            time_format=time_format,
            precompute=precompute,
            use_opengl=use_opengl,
            theme=theme,
            overview_mode=overview_mode,
            splash=splash,
        )
    elif isinstance(inst, Evoked):
        if start is not None or stop is not None:
            inst = inst.copy().crop(start, stop)
        sources = ica.get_sources(inst)
        fig = _plot_ica_sources_evoked(
            evoked=sources,
            picks=picks,
            exclude=exclude,
            title=title,
            labels=getattr(ica, "labels_", None),
            show=show,
            ica=ica,
        )
    else:
        raise ValueError("Data input must be of Raw or Epochs type")

    return fig


def _create_properties_layout(figsize=None, fig=None):
    """Create main figure and axes layout used by plot_ica_properties."""
    import matplotlib.pyplot as plt

    if fig is not None and figsize is not None:
        raise ValueError("Cannot specify both fig and figsize.")
    if figsize is None:
        figsize = [7.0, 6.0]
    if fig is None:
        fig = plt.figure(figsize=figsize, facecolor=[0.95] * 3)

    axes_params = (
        ("topomap", [0.08, 0.5, 0.3, 0.45]),
        ("image", [0.5, 0.6, 0.45, 0.35]),
        ("erp", [0.5, 0.5, 0.45, 0.1]),
        ("spectrum", [0.08, 0.1, 0.32, 0.3]),
        ("variance", [0.5, 0.1, 0.45, 0.25]),
    )
    axes = [fig.add_axes(loc, label=name) for name, loc in axes_params]

    return fig, axes


def _plot_ica_properties(
    pick,
    ica,
    psds_mean,
    freqs,
    plot_lowpass_edge,
    this_epochs_src,
    set_title_and_labels,
    plot_std,
    psd_ylabel,
    spectrum_std,
    log_scale,
    topomap_args,
    image_args,
    fig,
    axes,
    kind,
    bad_indices,
):
    """Plot ICA properties (helper)."""
    from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
    from scipy.stats import gaussian_kde

    topo_ax, image_ax, erp_ax, spec_ax, var_ax = axes

    # plotting
    # --------
    # component topomap
    _plot_ica_topomap(ica, pick, show=False, axes=topo_ax, **topomap_args)
    topo_ax._ch_type = _get_plot_ch_type(
        ica,
        ch_type=None,
        allow_ref_meg=ica.allow_ref_meg,
    )

    # image and erp
    n_trials = len(this_epochs_src)
    epoch_var = np.var(this_epochs_src.get_data(), axis=-1)
    assert epoch_var.shape[1] == 1  # single channel
    epoch_var = epoch_var[:, 0]
    assert epoch_var.shape == (len(this_epochs_src),)
    this_epochs_src._data[bad_indices] = 0
    plot_epochs_image(
        this_epochs_src,
        picks=[0],
        axes=[image_ax, erp_ax],
        combine=None,
        colorbar=False,
        show=False,
        **image_args,
    )

    # spectrum
    spec_ax.plot(freqs, psds_mean, color="k")
    if plot_std:
        spec_ax.fill_between(
            freqs,
            psds_mean - spectrum_std[0],
            psds_mean + spectrum_std[1],
            color="k",
            alpha=0.2,
        )
    if plot_lowpass_edge:
        spec_ax.axvline(
            this_epochs_src.info["lowpass"], lw=2, linestyle="--", color="k", alpha=0.2
        )

    # epoch variance
    good_indices = np.setdiff1d(np.arange(n_trials), bad_indices)
    var_ax_divider = make_axes_locatable(var_ax)
    hist_ax = var_ax_divider.append_axes("right", size="33%", pad="2.5%", sharey=var_ax)
    facecolor = np.zeros((len(epoch_var), 3))
    alpha = np.full(len(epoch_var), 0.5)
    # rejected epochs in red
    facecolor[bad_indices] = [1, 0, 0]
    alpha[bad_indices] = 0.75
    var_ax.scatter(
        np.arange(n_trials), epoch_var, alpha=alpha, facecolor=facecolor, lw=0
    )
    # compute percentage of dropped epochs
    var_percent = 100 * len(bad_indices) / n_trials

    # histogram & histogram
    epoch_var_good = epoch_var[good_indices]
    _, counts, _ = hist_ax.hist(
        epoch_var_good, orientation="horizontal", color="k", alpha=0.5
    )

    # kde
    try:
        kde = gaussian_kde(epoch_var_good)
    except np.linalg.LinAlgError:
        pass  # singular: happens when there is nothing plotted
    else:
        x = np.linspace(epoch_var_good.min(), epoch_var_good.max(), 50)
        kde_ = kde(x)
        kde_ /= kde_.max() or 1.0
        kde_ *= hist_ax.get_xlim()[-1] * 0.9
        hist_ax.plot(kde_, x, color="k")

    # aesthetics
    # ----------
    set_title_and_labels(image_ax, kind + " image and ERP/ERF", [], kind)

    # erp
    set_title_and_labels(erp_ax, [], "Time (s)", "AU")
    erp_ax.spines["right"].set_color("k")
    erp_ax.set_xlim(this_epochs_src.times[[0, -1]])
    # remove half of yticks if more than 5
    yt = erp_ax.get_yticks()
    if len(yt) > 5:
        erp_ax.set_yticks(yt[::2])

    # remove xticks - erp plot shows xticks for both image and erp plot
    image_ax.set_xticks([])
    yt = image_ax.get_yticks()
    image_ax.set_yticks(yt[1:])
    image_ax.set_ylim([-0.5, n_trials + 0.5])

    def _set_scale(ax, scale):
        """Set the scale of a matplotlib axis."""
        ax.set_xscale(scale)
        ax.set_yscale(scale)
        ax.relim()
        ax.autoscale()

    # spectrum
    set_title_and_labels(spec_ax, "Spectrum", "Frequency (Hz)", psd_ylabel)
    spec_ax.yaxis.labelpad = 0
    spec_ax.set_xlim(freqs[[0, -1]])
    if log_scale:
        _set_scale(spec_ax, "log")

    # epoch variance
    var_ax_title = f"Dropped segments: {var_percent:.2f} %"
    set_title_and_labels(var_ax, var_ax_title, kind, "Variance (AU)")

    hist_ax.set_ylabel("")
    hist_ax.set_yticks([])
    set_title_and_labels(hist_ax, None, None, None)

    def _plot_ica_properties_on_press(event, ica, pick, topomap_args):
        """Handle keypress events for ica properties plot."""
        import matplotlib.pyplot as plt

        fig = event.canvas.figure
        if event.key == "escape":
            plt.close(fig)
        if event.key in ("t", "l"):
            ax_labels = [ax.get_label() for ax in fig.axes]
            if event.key == "t":
                ax = fig.axes[ax_labels.index("topomap")]
                ax.clear()
                ch_types = list(set(ica.get_channel_types()))
                ch_type = ch_types[(ch_types.index(ax._ch_type) + 1) % len(ch_types)]
                _plot_ica_topomap(
                    ica, pick, ch_type=ch_type, show=False, axes=ax, **topomap_args
                )
                ax._ch_type = ch_type
            elif event.key == "l":
                ax = fig.axes[ax_labels.index("spectrum")]
                _set_scale(ax, "linear" if ax.get_xscale() == "log" else "log")
            del ax
            fig.canvas.draw()

    # add keypress event handler
    fig.canvas.mpl_connect(
        "key_press_event",
        lambda event: _plot_ica_properties_on_press(event, ica, pick, topomap_args),
    )

    return fig


def _get_psd_label_and_std(this_psd, dB, ica, num_std, *, estimate):
    """Handle setting up PSD for one component, for plot_ica_properties."""
    psd_ylabel = _convert_psds(
        this_psd, dB, estimate=estimate, scaling=1.0, unit="AU", first_dim="epoch"
    )
    psds_mean = this_psd.mean(axis=0)
    diffs = this_psd - psds_mean
    # the distribution of power for each frequency bin is highly
    # skewed so we calculate std for values below and above average
    # separately - this is used for fill_between shade
    with warnings.catch_warnings():  # mean of empty slice
        warnings.simplefilter("ignore")
        spectrum_std = [
            [np.sqrt((d[d < 0] ** 2).mean(axis=0)) for d in diffs.T],
            [np.sqrt((d[d > 0] ** 2).mean(axis=0)) for d in diffs.T],
        ]
    spectrum_std = np.array(spectrum_std) * num_std

    return psd_ylabel, psds_mean, spectrum_std


@verbose_static("reject_by_annotation_raw", "estimate_plot_psd")
def plot_ica_properties(
    ica,
    inst,
    picks=None,
    axes=None,
    dB=True,
    plot_std=True,
    log_scale=False,
    topomap_args=None,
    image_args=None,
    psd_args=None,
    figsize=None,
    show=True,
    reject="auto",
    reject_by_annotation=True,
    *,
    estimate="power",
    verbose=None,
):
    """Display component properties.

    Properties include the topography, epochs image, ERP/ERF, power
    spectrum, and epoch variance.

    Parameters
    ----------
    ica : instance of mne.preprocessing.ICA
        The ICA solution.
    inst : instance of Epochs or Raw
        The data to use in plotting properties.

        .. note::
           You can interactively cycle through topographic maps for different
           channel types by pressing :kbd:`T`.
    picks : int | list of int | slice | None
        Indices of the independent components (ICs) to visualize.
        If an integer, represents the index of the IC to pick.
        Multiple ICs can be selected using a list of int or a slice.
        The indices are 0-indexed, so ``picks=1`` will pick the second
        IC: ``ICA001``. ``None`` will pick the first 5 components.
    axes : list of Axes | None
        List of five matplotlib axes to use in plotting: [topomap_axis,
        image_axis, erp_axis, spectrum_axis, variance_axis]. If None a new
        figure with relevant axes is created. Defaults to None.
    dB : bool
        Whether to plot spectrum in dB. Defaults to True.
    plot_std : bool | float
        Whether to plot standard deviation/confidence intervals in ERP/ERF and
        spectrum plots.
        Defaults to True, which plots one standard deviation above/below for
        the spectrum. If set to float allows to control how many standard
        deviations are plotted for the spectrum. For example 2.5 will plot 2.5
        standard deviation above/below.
        For the ERP/ERF, by default, plot the 95 percent parametric confidence
        interval is calculated. To change this, use ``ci`` in ``ts_args`` in
        ``image_args`` (see below).
    log_scale : bool
        Whether to use a logarithmic frequency axis to plot the spectrum.
        Defaults to ``False``.

        .. note::
           You can interactively toggle this setting by pressing :kbd:`L`.

        .. versionadded:: 1.1
    topomap_args : dict | None
        Dictionary of arguments to ``plot_topomap``. If None, doesn't pass any
        additional arguments. Defaults to None.
    image_args : dict | None
        Dictionary of arguments to ``plot_epochs_image``. If None, doesn't pass
        any additional arguments. Defaults to None.
    psd_args : dict | None
        Dictionary of arguments to :meth:`~mne.Epochs.compute_psd`. If
        ``None``, doesn't pass any additional arguments. Defaults to ``None``.
    figsize : array-like, shape (2,) | None
        Allows to control size of the figure. If None, the figure size
        defaults to [7., 6.].
    show : bool
        Show figure if True.
    reject : 'auto' | dict | None
        Allows to specify rejection parameters used to drop epochs
        (or segments if continuous signal is passed as inst).
        If None, no rejection is applied. The default is 'auto',
        which applies the rejection parameters used when fitting
        the ICA object.
    reject_by_annotation : bool
        Whether to omit bad segments from the data before fitting. If ``True``
        (default), annotated segments whose description begins with ``'bad'`` are
        omitted. If ``False``, no rejection based on annotations is performed.

        Has no effect if ``inst`` is not a :class:`mne.io.Raw` object.

        .. versionadded:: 0.21.0
    estimate : str, {'power', 'amplitude'}
        Can be "power" for power spectral density (PSD; default), "amplitude" for
        amplitude spectrum density (ASD).

        .. versionadded:: 1.8.0
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    Returns
    -------
    fig : list
        List of matplotlib figures.

    Notes
    -----
    .. versionadded:: 0.13
    """
    return _fast_plot_ica_properties(
        ica,
        inst,
        picks=picks,
        axes=axes,
        dB=dB,
        plot_std=plot_std,
        log_scale=log_scale,
        topomap_args=topomap_args,
        image_args=image_args,
        psd_args=psd_args,
        figsize=figsize,
        show=show,
        reject=reject,
        reject_by_annotation=reject_by_annotation,
        verbose=verbose,
        estimate=estimate,
        precomputed_data=None,
    )


def _fast_plot_ica_properties(
    ica,
    inst,
    picks=None,
    axes=None,
    dB=True,
    plot_std=True,
    log_scale=False,
    topomap_args=None,
    image_args=None,
    psd_args=None,
    figsize=None,
    show=True,
    reject="auto",
    precomputed_data=None,
    reject_by_annotation=True,
    *,
    estimate="power",
    verbose=None,
):
    """Display component properties."""
    from ..preprocessing import ICA

    # input checks and defaults
    # -------------------------
    _validate_type(ica, ICA, "ica", "ICA")
    _validate_type(plot_std, (bool, "numeric"), "plot_std")
    if isinstance(plot_std, bool):
        num_std = 1.0 if plot_std else 0.0
    else:
        plot_std = True
    num_std = float(plot_std)

    limit = min(5, ica.n_components_) if picks is None else ica.n_components_
    picks = _picks_to_idx(ica.n_components_, picks, picks_on="components")[:limit]

    if axes is None:
        fig, axes = _create_properties_layout(figsize=figsize)
    else:
        if len(picks) > 1:
            raise ValueError("Only a single pick can be drawn to a set of axes.")
        from .utils import _validate_if_list_of_axes

        _validate_if_list_of_axes(axes, obligatory_len=5)
        fig = axes[0].get_figure()

    psd_args = dict() if psd_args is None else psd_args
    topomap_args = dict() if topomap_args is None else topomap_args
    image_args = dict() if image_args is None else image_args
    image_args["ts_args"] = dict(truncate_xaxis=False, show_sensors=False)
    if plot_std:
        from ..stats.parametric import _parametric_ci

        image_args["ts_args"]["ci"] = _parametric_ci
    elif "ts_args" not in image_args or "ci" not in image_args["ts_args"]:
        image_args["ts_args"]["ci"] = False

    for item_name, item in (
        ("psd_args", psd_args),
        ("topomap_args", topomap_args),
        ("image_args", image_args),
    ):
        _validate_type(item, dict, item_name, "dictionary")
    _validate_type(dB, (bool, None), "dB")
    _validate_type(log_scale, (bool, None), "log_scale")

    # calculations
    # ------------
    if isinstance(precomputed_data, tuple):
        kind, bad_indices, epochs_src = precomputed_data
    else:
        kind, bad_indices, epochs_src = _prepare_data_ica_properties(
            inst, ica, reject_by_annotation, reject
        )
    del reject, inst
    epochs_src_picked = epochs_src.copy().pick(picks)
    del epochs_src
    good_indices = np.setdiff1d(np.arange(len(epochs_src_picked)), bad_indices)

    # spectrum
    Nyquist = epochs_src_picked.info["sfreq"] / 2.0
    lp = epochs_src_picked.info["lowpass"]
    if "fmax" not in psd_args:
        psd_args["fmax"] = min(lp * 1.25, Nyquist)
    plot_lowpass_edge = lp < Nyquist and (psd_args["fmax"] > lp)
    # we've already restricted picks in epochs_src_picked, so here we do picks=all
    spectrum = epochs_src_picked[good_indices].compute_psd(picks="all", **psd_args)
    psds, freqs = spectrum.get_data(return_freqs=True, picks="all", exclude=[])
    # we also pass exclude=[] so that when this is called by right-clicking in
    # a plot_sources() window on an ICA component name that has been marked as
    # bad, we can still get a plot of it.

    def set_title_and_labels(ax, title, xlab, ylab):
        if title:
            ax.set_title(title)
        if xlab:
            ax.set_xlabel(xlab)
        if ylab:
            ax.set_ylabel(ylab)
        ax.axis("auto")
        ax.tick_params("both", labelsize=8)
        ax.axis("tight")

    # plot
    # ----
    all_fig = list()
    for idx, pick in enumerate(picks):
        # calculate component-specific spectrum stuff
        psd_ylabel, psds_mean, spectrum_std = _get_psd_label_and_std(
            psds[:, idx, :].copy(),
            dB,
            ica,
            num_std,
            estimate=estimate,
        )

        # if more than one component, spawn additional figures and axes
        if idx > 0:
            fig, axes = _create_properties_layout(figsize=figsize)

        # the actual plot
        fig = _plot_ica_properties(
            pick,
            ica,
            psds_mean,
            freqs,
            plot_lowpass_edge,
            epochs_src_picked.copy().pick(picks=[idx]),
            set_title_and_labels,
            plot_std,
            psd_ylabel,
            spectrum_std,
            log_scale,
            topomap_args,
            image_args,
            fig,
            axes,
            kind,
            bad_indices,
        )
        all_fig.append(fig)

    plt_show(show)
    return all_fig


def _prepare_data_ica_properties(inst, ica, reject_by_annotation=True, reject="auto"):
    """Prepare Epochs sources to plot ICA properties.

    Parameters
    ----------
    ica : instance of mne.preprocessing.ICA
        The ICA solution.
    inst : instance of Epochs or Raw
        The data to use in plotting properties.
    reject_by_annotation : bool
        [description], by default True
    reject : str
        [description], by default 'auto'

    Returns
    -------
    kind : str
        "Segment" for BaseRaw and "Epochs" for BaseEpochs
    dropped_indices : list
        Dropped epochs indexes.
    epochs_src : instance of Epochs
        Segmented data of ICA sources.
    data : array of shape (n_epochs, n_ica_sources, n_times)
        A view on epochs ICA sources data.
    """
    from ..epochs import BaseEpochs, Epochs, make_fixed_length_events
    from ..io import BaseRaw, RawArray

    _validate_type(inst, (BaseRaw, BaseEpochs), "inst", "Raw or Epochs")
    bad_indices = []
    if isinstance(inst, BaseRaw):
        # when auto, delegate reject to the ica

        if reject == "auto":
            reject = ica.reject_
        # First we try making epochs in the normal way and see if we have enough
        events = make_fixed_length_events(inst, duration=2)
        kwargs = dict(
            tmin=0,
            tmax=2 - 1.0 / inst.info["sfreq"],
            baseline=None,
            verbose="error",
            proj=False,
        )
        epochs = Epochs(
            inst,
            events,
            reject=reject,
            reject_by_annotation=reject_by_annotation,
            preload=False,
            **kwargs,
        ).drop_bad(verbose="error")
        # If all epochs were dropped, stitch the good segments according to
        # reject_by_annotation back together and get sources for those, subject to
        # the reject param
        if reject_by_annotation and len(epochs) == 0:
            good_data = inst.get_data(reject_by_annotation="omit")
            inst_stitched = RawArray(good_data, inst.info.copy(), verbose="error")
            events_stitched = make_fixed_length_events(inst_stitched, duration=2)
            epochs_stitched = Epochs(
                inst_stitched,
                events_stitched,
                reject=reject,
                reject_by_annotation=False,
                preload=False,
                **kwargs,
            ).drop_bad(verbose="error")
            got_samps = len(epochs_stitched) * len(epochs_stitched.times)
            min_samples = int(2 * inst.info["sfreq"])
            if got_samps >= min_samples:
                inst = inst_stitched
                events = events_stitched
                epochs = epochs_stitched
        epochs_src = Epochs(
            ica.get_sources(inst),
            events,
            # We have already rejected by annotation and reject above, but we don't
            # here so we can keep data for bad epochs around
            reject=None,
            reject_by_annotation=False,
            preload=True,
            **kwargs,
        )
        bad_indices = np.where([len(log) for log in epochs.drop_log])[0]
        kind = "Segment"
        assert len(epochs_src) == len(epochs) + len(bad_indices)
        if len(epochs_src) == len(bad_indices):
            raise RuntimeError(
                f"No clean 2-second segments found out of {len(events)} using "
                f"{reject=} and {reject_by_annotation=}."
            )
    else:
        epochs_src = ica.get_sources(inst)
        kind = "Epochs"
    return kind, bad_indices, epochs_src


def _plot_ica_sources_evoked(evoked, picks, exclude, title, show, ica, labels=None):
    """Plot average over epochs in ICA space.

    Parameters
    ----------
    evoked : instance of mne.Evoked
        The Evoked to be used.
    %(picks_base)s all sources in the order as fitted.
    exclude : array-like of int
        The components marked for exclusion. If None (default), ICA.exclude
        will be used.
    title : str
        The figure title.
    show : bool
        Show figure if True.
    labels : None | dict
        The ICA labels attribute.
    """
    import matplotlib.pyplot as plt

    if title is None:
        title = "Reconstructed latent sources, time-locked"

    fig, axes = plt.subplots(1, layout="constrained")
    ax = axes
    axes = [axes]
    # ms changed to s for consistency with other plotting functions
    time_unit, times = _check_time_unit("s", evoked.times)

    # plot unclassified sources and label excluded ones
    picks = np.sort(picks)

    # plot parameters
    data = evoked.data
    info = evoked.info
    units = _handle_default("units", None)
    scalings = _handle_default("scalings", None)
    titles = _handle_default("titles", None)
    types = np.array(evoked.info.get_channel_types(picks), str)
    ch_types_used = ["misc"]

    if labels is not None:
        labels_used = [k for k in labels if "/" not in k]

    exclude_labels = list()
    for ii in picks:
        if ii in exclude:
            line_label = ica._ica_names[ii]
            if labels is not None:
                annot = list()
                for this_label in labels_used:
                    indices = labels[this_label]
                    if ii in indices:
                        annot.append(this_label)

                if annot:
                    line_label += " – " + ", ".join(annot)  # Unicode en-dash
            exclude_labels.append(line_label)
        else:
            exclude_labels.append(None)
    label_props = [("k", "-") if lb is None else ("r", "-") for lb in exclude_labels]
    styles = ["-", "--", ":", "-."]
    if labels is not None:
        # differentiate categories by linestyle and components by color
        col_lbs = [it for it in exclude_labels if it is not None]
        cmap = _get_cmap("tab10", len(col_lbs))

        unique_labels = set()
        for label in exclude_labels:
            if label is None:
                continue
            elif " – " in label:
                unique_labels.add(label.split(" – ")[1])
            else:
                unique_labels.add("")

        # Determine up to 4 different styles for n categories
        cat_styles = dict(
            zip(
                unique_labels,
                map(
                    lambda ux: styles[int(ux % len(styles))], range(len(unique_labels))
                ),
            )
        )
        for label_idx, label in enumerate(exclude_labels):
            if label is not None:
                color = cmap(col_lbs.index(label))
                if " – " in label:
                    label_name = label.split(" – ")[1]
                else:
                    label_name = ""
                style = cat_styles[label_name]
                label_props[label_idx] = (color, style)

    # zorder independent of data passed
    def zorder(_):
        return [2 if exc_label is None else 10 for exc_label in exclude_labels]

    lines = _plot_lines(
        data=data,
        info=info,
        picks=picks,
        fig=fig,
        axes=axes,
        spatial_colors=False,
        unit=False,
        units=units,
        scalings=scalings,
        hline=None,
        gfp=False,
        types=types,
        zorder=zorder,
        xlim="tight",
        ylim=None,
        times=times,
        bad_ch_idx=[],
        titles=titles,
        ch_types_used=ch_types_used,
        selectable=True,
        psd=False,
        line_alpha=1.0,
        nave=evoked.nave,
        time_unit=time_unit,
        sphere=None,
        highlight=None,
        linewidth=1.5,
        label_props=label_props,
    )

    ax.set(title=title, xlim=times[[0, -1]], xlabel="Time (s)", ylabel="(NA)")
    leg_lines_labels = list(
        zip(
            *[
                (line, label)
                for line, label in zip(lines[0], exclude_labels)
                if label is not None
            ]
        )
    )
    if len(leg_lines_labels):
        leg_lines, leg_labels = leg_lines_labels
        ax.legend(leg_lines, leg_labels, loc="best")

    plt_show(show)
    return fig


def plot_ica_scores(
    ica,
    scores,
    exclude=None,
    labels=None,
    axhline=None,
    title="ICA component scores",
    figsize=None,
    n_cols=None,
    show=True,
):
    """Plot scores related to detected components.

    Use this function to asses how well your score describes outlier
    sources and how well you were detecting them.

    Parameters
    ----------
    ica : instance of mne.preprocessing.ICA
        The ICA object.
    scores : array-like of float, shape (n_ica_components,) | list of array
        Scores based on arbitrary metric to characterize ICA components.
    exclude : array-like of int
        The components marked for exclusion. If None (default), ICA.exclude
        will be used.
    labels : str | list | 'ecg' | 'eog' | None
        The labels to consider for the axes tests. Defaults to None.
        If list, should match the outer shape of ``scores``.
        If 'ecg' or 'eog', the ``labels_`` attributes will be looked up.
        Note that '/' is used internally for sublabels specifying ECG and
        EOG channels.
    axhline : float
        Draw horizontal line to e.g. visualize rejection threshold.
    title : str
        The figure title.
    figsize : tuple of int | None
        The figure size. If None it gets set automatically.
    n_cols : int | None
        Scores are plotted in a grid. This parameter controls how
        many to plot side by side before starting a new row. By
        default, a number will be chosen to make the grid as square as
        possible.
    show : bool
        Show figure if True.

    Returns
    -------
    fig : instance of Figure
        The figure object.
    """
    import matplotlib.pyplot as plt

    my_range = np.arange(ica.n_components_)
    if exclude is None:
        exclude = ica.exclude
    exclude = np.unique(exclude)
    if not isinstance(scores[0], list | np.ndarray):
        scores = [scores]
    n_scores = len(scores)

    if n_cols is None:
        # prefer more rows.
        n_rows = int(np.ceil(np.sqrt(n_scores)))
        n_cols = (n_scores - 1) // n_rows + 1
    else:
        n_cols = min(n_scores, n_cols)
        n_rows = (n_scores - 1) // n_cols + 1

    if figsize is None:
        figsize = (6.4 * n_cols, 2.7 * n_rows)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=figsize, sharex=True, sharey=True, layout="constrained"
    )

    if isinstance(axes, np.ndarray):
        axes = axes.flatten()
    else:
        axes = [axes]

    fig.suptitle(title)

    if labels == "ecg":
        labels = [label for label in ica.labels_ if label.startswith("ecg/")]
        labels.sort(key=lambda label: label.split("/")[1])  # sort by index
        if len(labels) == 0:
            labels = [label for label in ica.labels_ if label.startswith("ecg")]
    elif labels == "eog":
        labels = [label for label in ica.labels_ if label.startswith("eog/")]
        labels.sort(key=lambda label: label.split("/")[1])  # sort by index
        if len(labels) == 0:
            labels = [label for label in ica.labels_ if label.startswith("eog")]
    elif isinstance(labels, str):
        labels = [labels]
    elif labels is None:
        labels = (None,) * n_scores

    if len(labels) != n_scores:
        raise ValueError(f"Need as many labels ({len(labels)}) as scores ({n_scores})")

    for label, this_scores, ax in zip(labels, scores, axes):
        if len(my_range) != len(this_scores):
            raise ValueError(
                "The length of `scores` must equal the number of ICA components."
            )
        ax.bar(my_range, this_scores, color="gray", edgecolor="k")
        for excl in exclude:
            ax.bar(my_range[excl], this_scores[excl], color="r", edgecolor="k")
        if axhline is not None:
            if np.isscalar(axhline):
                axhline = [axhline]
            for axl in axhline:
                ax.axhline(axl, color="r", linestyle="--")
        ax.set_ylabel("score")

        if label is not None:
            if "eog/" in label:
                split = label.split("/")
                label = ", ".join([split[0], split[2]])
            elif "/" in label:
                label = ", ".join(label.split("/"))
            ax.set_title(f"({label})")
        ax.set_xlabel("ICA components")
        ax.set_xlim(-0.6, len(this_scores) - 0.4)
    fig.canvas.draw()
    plt_show(show)
    return fig


@verbose_static(
    "picks_base", "title_none", "show", "n_pca_components_apply", "on_baseline_ica"
)
def plot_ica_overlay(
    ica,
    inst,
    exclude=None,
    picks=None,
    start=None,
    stop=None,
    title=None,
    show=True,
    n_pca_components=None,
    *,
    on_baseline="warn",
    mode=None,
    verbose=None,
):
    """Overlay of raw and cleaned signals given the unmixing matrix.

    This method helps visualizing signal quality and artifact rejection.

    Parameters
    ----------
    ica : instance of mne.preprocessing.ICA
        The ICA object.
    inst : instance of Raw or Evoked
        The signal to plot. If `~mne.io.Raw`, the raw data per channel type is displayed
        before and after cleaning. A second panel with the RMS for MEG sensors and the
        :term:`GFP` for EEG sensors is displayed. If `~mne.Evoked`, butterfly traces for
        signals before and after cleaning will be superimposed.
    exclude : array-like of int | None
        The components marked for exclusion. If ``None`` (default), the components
        listed in ``ICA.exclude`` will be used.
    picks : str | array-like | slice | None
        Channels to include. Slices and lists of integers will be interpreted as
        channel indices. In lists, channel *type* strings (e.g., ``['meg',
        'eeg']``) will pick channels of those types, channel *name* strings (e.g.,
        ``['MEG0111', 'MEG2623']`` will pick the given channels. Can also be the
        string values ``'all'`` to pick all channels, or ``'data'`` to pick
        :term:`data channels`. None (default) will pick
        all channels that were included during fitting.
    start, stop : float | None
       The first and last time point (in seconds) of the data to plot. For
       ``inst`` as `~mne.io.Raw` with ``mode='static'``, ``start=None`` and
       ``stop=None`` translate into ``start=0.`` and ``stop=3.``. With
       ``mode='browser'``, ``start`` and ``stop`` set the initial visible window
       (defaulting to ``start=0.`` and ``duration=10.``, clamped to recording
       bounds) while cleaning the full recording for scrolling. For
       `~mne.Evoked`, ``None`` refers to the beginning and end of the evoked
       signal.
    title : str | None
        The title of the generated figure. If ``None`` (default), no title is
        displayed.
    show : bool
        Show the figure if ``True``. When shown, blocking follows
        :func:`matplotlib.pyplot.show`: the call blocks until the window is closed
        unless Matplotlib's interactive mode is on (enabled with
        :func:`matplotlib.pyplot.ion` or IPython's ``%%matplotlib`` magic command),
        in which case it returns immediately. Interactive mode is off by default, so
        a plain script or REPL blocks. Pass ``show=False`` to build several figures
        and display them together with a single :func:`matplotlib.pyplot.show` call.
    n_pca_components : int | float | None
        The number of PCA components to be kept, either absolute (int)
        or fraction of the explained variance (float). If None (default),
        the ``ica.n_pca_components`` from initialization will be used in 0.22;
        in 0.23 all components will be used.

        .. versionadded:: 0.22
    on_baseline : str
        How to handle baseline-corrected epochs or evoked data.
        Can be ``'raise'`` to raise an error, ``'warn'`` (default) to emit a
        warning, ``'ignore'`` to ignore, or "reapply" to reapply the baseline
        after applying ICA.

        .. versionadded:: 1.2
    mode : str | None
        Plotting mode when ``inst`` is a :class:`~mne.io.Raw` instance. Can be
        ``'static'`` (the legacy multi-panel figure) or ``'browser'`` (the
        interactive :meth:`raw.plot(overlay=...)<mne.io.Raw.plot>` browser,
        using ``raw.plot()``'s default non-blocking ``block=False`` behavior).
        ``None`` (default) currently falls back to ``'static'`` with a
        ``FutureWarning``; the default will change to ``'browser'`` in 1.16.
        Ignored when ``inst`` is an :class:`~mne.Evoked` instance.

        .. versionadded:: 1.14
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    Returns
    -------
    fig : instance of Figure
        The figure (an interactive Matplotlib figure when ``mode='browser'``).
    """
    # avoid circular imports
    from ..evoked import Evoked
    from ..io import BaseRaw
    from ..preprocessing.ica import _check_start_stop

    if ica.current_fit == "unfitted":
        raise RuntimeError("You need to fit the ICA first")

    _validate_type(inst, (BaseRaw, Evoked), "inst", "Raw or Evoked")
    _check_option("mode", mode, (None, "static", "browser"))
    if title is None:
        title = "Signals before (red) and after (black) cleaning"
        if isinstance(inst, BaseRaw) and mode == "browser":
            title = "Signals before and after ICA cleaning"
    picks = ica.ch_names if picks is None else picks
    picks = _picks_to_idx(inst.info, picks, exclude=())
    if exclude is None:
        exclude = ica.exclude
    if not isinstance(exclude, np.ndarray | list):
        raise TypeError(f"exclude must be of type list. Got {type(exclude)}")
    if isinstance(inst, BaseRaw):
        if mode is None:
            warn(
                "The default static Raw plot in plot_ica_overlay is deprecated "
                "and will change to the interactive raw.plot(overlay=...) "
                "browser (currently supported by the 'matplotlib' backend) in "
                "1.16. Pass mode='browser' to use the interactive browser now, "
                "or mode='static' to suppress this warning.",
                FutureWarning,
            )
            mode = "static"
        start_sec = 0.0 if start is None else float(start)
        if not np.isfinite(start_sec):
            raise ValueError(f"start must be finite, got {start}")
        if mode == "browser":
            from ._figure import _check_overlay_backend

            _check_overlay_backend()
            sfreq = float(inst.info["sfreq"])
            max_time = float(inst.times[-1])
            if start_sec < 0.0 or start_sec > max_time:
                raise ValueError(
                    f"start ({start_sec}) must be within [0.0, {max_time}]"
                )
            start_samp = int(round(start_sec * sfreq))
            if stop is not None:
                stop_sec = float(stop)
                if not np.isfinite(stop_sec):
                    raise ValueError(f"stop must be finite, got {stop}")
                if stop_sec <= start_sec:
                    raise ValueError(
                        f"stop ({stop_sec}) must be greater than start ({start_sec})"
                    )
                stop_samp = min(inst.n_times, int(round(stop_sec * sfreq)))
            else:
                stop_samp = min(inst.n_times, start_samp + int(round(10.0 * sfreq)))
            if stop_samp - start_samp < 2:
                raise ValueError(
                    f"Plot window starting at {start_sec} contains fewer than two "
                    "samples"
                )
            duration = (stop_samp - start_samp) / sfreq
            raw_cln = ica.apply(
                inst.copy().load_data(),
                exclude=exclude,
                start=None,
                stop=None,
                n_pca_components=n_pca_components,
            )
            return inst.plot(
                overlay=raw_cln,
                picks=picks,
                start=start_samp / sfreq,
                duration=duration,
                color="r",
                title=title,
                show=show,
            )
        stop_sec = 3.0 if stop is None else float(stop)
        start_samp, stop_samp = _check_start_stop(inst, start_sec, stop_sec)
        raw_cln = ica.apply(
            inst.copy().load_data(),
            exclude=exclude,
            start=start_samp,
            stop=stop_samp,
            n_pca_components=n_pca_components,
        )
        fig = _plot_ica_overlay_raw(
            raw=inst,
            raw_cln=raw_cln,
            picks=picks,
            start=start_samp,
            stop=stop_samp,
            title=title,
            show=show,
        )
    else:
        assert isinstance(inst, Evoked)
        inst = inst.copy().crop(start, stop)
        if picks is not None:
            with inst.info._unlock():
                inst.info["comps"] = []  # can be safely disabled
            inst.pick([inst.ch_names[p] for p in picks])
        evoked_cln = ica.apply(
            inst.copy(),
            exclude=exclude,
            n_pca_components=n_pca_components,
            on_baseline=on_baseline,
        )
        fig = _plot_ica_overlay_evoked(
            evoked=inst, evoked_cln=evoked_cln, title=title, show=show
        )

    return fig


def _plot_ica_overlay_raw(*, raw, raw_cln, picks, start, stop, title, show):
    """Plot evoked after and before ICA cleaning.

    Parameters
    ----------
    raw : Raw
        Raw data before exclusion of ICs.
    raw_cln : Raw
        Data after exclusion of ICs.
    picks : array of shape (n_channels_selected,)
        Array of selected channel indices.
    start : int
        Start time to plot in samples.
    stop : int
        Stop time to plot in samples.
    title : str
        Title of the figure(s).
    show : bool
        Show figure if True.

    Returns
    -------
    fig : instance of Figure
    """
    import matplotlib.pyplot as plt

    ch_types = raw.get_channel_types(picks=picks, unique=True)
    for ch_type in ch_types:
        if ch_type in ("mag", "grad"):
            fig, ax = plt.subplots(3, 1, sharex=True, layout="constrained")
        elif ch_type == "eeg" and not _has_eeg_average_ref_proj(
            raw.info, check_active=True
        ):
            fig, ax = plt.subplots(3, 1, sharex=True, layout="constrained")
        else:
            fig, ax = plt.subplots(2, 1, sharex=True, layout="constrained")
        fig.suptitle(title)

        # select sensors and retrieve data array
        picks_by_type = _picks_to_idx(raw.info, ch_type, exclude=())
        picks_ = np.intersect1d(picks, picks_by_type)
        data, times = raw[picks_, start:stop]
        data_cln, _ = raw_cln[picks_, start:stop]

        # plot all sensors of the same type together
        ax[0].plot(times, data.T, color="r")
        ax[0].plot(times, data_cln.T, color="k")
        _ch_type = DEFAULTS["titles"].get(ch_type, ch_type)
        ax[0].set(xlabel="Time (s)", xlim=times[[0, -1]], title=f"Raw {_ch_type} data")

        # second plot for M/EEG using GFP or RMS
        if ch_type == "eeg":  # Global Field Power
            ax[1].plot(times, np.std(data, axis=0), color="r")
            ax[1].plot(times, np.std(data_cln, axis=0), color="k")
            ax[1].set(
                xlabel="Time (s)",
                xlim=times[[0, -1]],
                title=f"{_ch_type} Global Field Power",
            )
        elif ch_type in ("mag", "grad"):  # RMS
            ax[1].plot(times, np.sqrt((data**2).mean(axis=0)), color="r")
            ax[1].plot(times, np.sqrt((data_cln**2).mean(axis=0)), color="k")
            ax[1].set(xlabel="Time (s)", xlim=times[[0, -1]], title=f"{_ch_type} RMS")

        # last plot with the average across all channels of the same type
        if ch_type != "eeg" or not _has_eeg_average_ref_proj(
            raw.info, check_active=True
        ):
            ax[-1].plot(times, data.mean(axis=0), color="r")
            ax[-1].plot(times, data_cln.mean(axis=0), color="k")
            ax[-1].set(
                xlabel="Time (s)",
                xlim=times[[0, -1]],
                title=f"Average across {_ch_type} channels",
            )
    plt_show(show)
    return fig


def _plot_ica_overlay_evoked(evoked, evoked_cln, title, show):
    """Plot evoked after and before ICA cleaning.

    Parameters
    ----------
    evoked : instance of mne.Evoked
        The Evoked before IC rejection.
    evoked_cln : instance of mne.Evoked
        The Evoked after IC rejection.
    title : str | None
        The title of the figure.
    show : bool
        If True, all open plots will be shown.

    Returns
    -------
    fig : instance of Figure
    """
    import matplotlib.pyplot as plt

    ch_types_used = [c for c in ["mag", "grad", "eeg"] if c in evoked]
    n_rows = len(ch_types_used)
    ch_types_used_cln = [c for c in ["mag", "grad", "eeg"] if c in evoked_cln]

    if len(ch_types_used) != len(ch_types_used_cln):
        raise ValueError("Raw and clean evokeds must match. Found different channels.")

    fig, axes = plt.subplots(n_rows, 1, layout="constrained")
    if title is None:
        title = "Average signal before (red) and after (black) ICA"
    fig.suptitle(title)
    axes = axes.flatten() if isinstance(axes, np.ndarray) else axes

    evoked.plot(axes=axes, show=False, time_unit="s", spatial_colors=False)
    for ax in fig.axes:
        for line in ax.get_lines():
            line.set_color("r")
    fig.canvas.draw()
    evoked_cln.plot(axes=axes, show=False, time_unit="s", spatial_colors=False)
    fig.canvas.draw()
    plt_show(show)
    return fig


def _plot_sources(
    ica,
    inst,
    picks,
    exclude,
    start,
    stop,
    show,
    title,
    block,
    show_scrollbars,
    show_first_samp,
    time_format,
    precompute,
    use_opengl,
    *,
    annotation_regex=".*",
    psd_args,
    theme=None,
    overview_mode=None,
    n_components=20,
    splash=True,
):
    """Plot the ICA components as a RawArray or EpochsArray."""
    from ..epochs import BaseEpochs, EpochsArray
    from ..io import BaseRaw, RawArray
    from ._figure import _get_browser

    # handle defaults / check arg validity
    is_raw = isinstance(inst, BaseRaw)
    is_epo = isinstance(inst, BaseEpochs)
    sfreq = inst.info["sfreq"]
    color = _handle_default("color", (0.0, 0.0, 0.0))
    units = _handle_default("units", None)
    scalings = (
        _compute_scalings(None, inst)
        if is_raw
        else _handle_default("scalings_plot_raw")
    )
    scalings["misc"] = 5.0
    scalings["whitened"] = 1.0
    unit_scalings = _handle_default("scalings", None)

    # data
    if is_raw:
        data = ica._transform_raw(inst, 0, len(inst.times))[picks]
    else:
        data = ica._transform_epochs(inst, concatenate=True)[picks]

    # events
    if is_epo:
        event_id_rev = {v: k for k, v in inst.event_id.items()}
        event_nums = inst.events[:, 2]
        event_color_dict = _make_event_color_dict(None, inst.events, inst.event_id)

    # channel properties / trace order / picks
    ch_names = list(ica._ica_names)  # copy
    ch_types = ["misc" for _ in picks]

    # add EOG/ECG channels if present
    eog_chs = pick_types(inst.info, meg=False, eog=True, ref_meg=False)
    ecg_chs = pick_types(inst.info, meg=False, ecg=True, ref_meg=False)
    for eog_idx in eog_chs:
        ch_names.append(inst.ch_names[eog_idx])
        ch_types.append("eog")
    for ecg_idx in ecg_chs:
        ch_names.append(inst.ch_names[ecg_idx])
        ch_types.append("ecg")
    extra_picks = np.concatenate((eog_chs, ecg_chs)).astype(int)
    if len(extra_picks):
        if is_raw:
            eog_ecg_data, _ = inst[extra_picks, :]
        else:
            eog_ecg_data = np.concatenate(inst.get_data(extra_picks), axis=1)
        data = np.append(data, eog_ecg_data, axis=0)
    picks = np.concatenate((picks, ica.n_components_ + np.arange(len(extra_picks))))
    ch_order = np.arange(len(picks))
    if n_components is None:
        n_components = 20
    n_components = min([n_components, len(picks)])
    ch_names_picked = [ch_names[x] for x in picks]

    # create info
    info = create_info(ch_names_picked, sfreq, ch_types=ch_types)
    with info._unlock():
        info["meas_date"] = inst.info["meas_date"]
    info["bads"] = [ch_names[x] for x in exclude if x in picks]
    if is_raw:
        inst_array = RawArray(data, info, inst.first_samp)
        inst_array._annotations = inst.annotations
    else:
        data = data.reshape(-1, len(inst), len(inst.times)).swapaxes(0, 1)
        inst_array = EpochsArray(data, info)

    # handle time dimension
    start = 0 if start is None else start
    _last = inst.times[-1] if is_raw else len(inst.events)
    stop = min(start + 20, _last) if stop is None else stop
    first_time = inst._first_time if show_first_samp else 0
    if is_raw:
        duration = stop - start
        start += first_time
    else:
        n_epochs = stop - start
        total_epochs = len(inst)
        epoch_n_times = len(inst.times)
        n_epochs = min(n_epochs, total_epochs)
        n_times = total_epochs * epoch_n_times
        duration = n_epochs * epoch_n_times / sfreq
        event_times = (
            np.arange(total_epochs) * epoch_n_times + inst.time_as_index(0)
        ) / sfreq
        # NB: this includes start and end of data:
        boundary_times = np.arange(total_epochs + 1) * epoch_n_times / sfreq
    if duration <= 0:
        raise RuntimeError("Stop must be larger than start.")

    # misc
    bad_color = "lightgray"
    title = "ICA components" if title is None else title
    precompute = _handle_precompute(precompute)

    params = dict(
        inst=inst_array,
        ica=ica,
        ica_inst=inst,
        info=info,
        # channels and channel order
        ch_names=np.array(ch_names_picked),
        ch_types=np.array(ch_types),
        ch_order=ch_order,
        picks=picks,
        n_channels=n_components,
        picks_data=list(),
        # time
        t_start=start if is_raw else boundary_times[start],
        duration=duration,
        n_times=inst.n_times if is_raw else n_times,
        first_time=first_time,
        time_format=time_format,
        decim=1,
        # events
        event_times=None if is_raw else event_times,
        annotation_regex=annotation_regex,
        # preprocessing
        projs=list(),
        projs_on=np.array([], dtype=bool),
        apply_proj=False,
        remove_dc=True,  # for EOG/ECG
        filter_coefs=None,
        filter_bounds=None,
        noise_cov=None,
        # scalings
        scalings=scalings,
        units=units,
        unit_scalings=unit_scalings,
        # colors
        ch_color_bad=bad_color,
        ch_color_dict=color,
        # display
        butterfly=False,
        clipping=None,
        scrollbars_visible=show_scrollbars,
        scalebars_visible=False,
        zero_line_visible=False,
        window_title=title,
        precompute=precompute,
        use_opengl=use_opengl,
        theme=theme,
        overview_mode=overview_mode,
        psd_args=psd_args,
        splash=splash,
    )
    if is_epo:
        params.update(
            n_epochs=n_epochs,
            boundary_times=boundary_times,
            event_id_rev=event_id_rev,
            event_color_dict=event_color_dict,
            event_nums=event_nums,
            epoch_color_bad=(1, 0, 0),
            epoch_colors=None,
            xlabel="Epoch number",
        )

    fig = _get_browser(show=show, block=block, **params)

    return fig
