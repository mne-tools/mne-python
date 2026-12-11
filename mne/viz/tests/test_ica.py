# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal, assert_equal

from mne import (
    Annotations,
    Epochs,
    create_info,
    make_fixed_length_epochs,
    make_fixed_length_events,
    pick_types,
    read_cov,
    read_events,
    read_evokeds,
)
from mne.datasets import testing
from mne.io import RawArray, read_raw_fif
from mne.preprocessing import ICA, create_ecg_epochs, create_eog_epochs
from mne.utils import _record_warnings, catch_logging, check_version
from mne.viz import ui_events
from mne.viz.ica import _create_properties_layout, plot_ica_properties
from mne.viz.utils import _fake_click, _fake_keypress

base_dir = Path(__file__).parents[2] / "io" / "tests" / "data"
evoked_fname = base_dir / "test-ave.fif"
raw_fname = base_dir / "test_raw.fif"
cov_fname = base_dir / "test-cov.fif"
event_name = base_dir / "test-eve.fif"
event_id, tmin, tmax = 1, -0.1, 0.2
raw_ctf_fname = base_dir / "test_ctf_raw.fif"

testing_path = testing.data_path(download=False)
opm_fname = testing_path / "OPM" / "opm-evoked-ave.fif"

pytest.importorskip("sklearn")


def _get_raw(preload=False):
    """Get raw data."""
    return read_raw_fif(raw_fname, preload=preload)


def _get_events():
    """Get events."""
    return read_events(event_name)


def _get_picks(raw):
    """Get picks."""
    return [0, 1, 2, 6, 7, 8, 12, 13, 14]  # take a only few channels


def _get_epochs():
    """Get epochs."""
    raw = _get_raw()
    events = _get_events()
    picks = _get_picks(raw)
    with pytest.warns(RuntimeWarning, match="projection"):
        epochs = Epochs(raw, events[:10], event_id, tmin, tmax, picks=picks)
    return epochs


def _trace_click_xy(fig, trace_idx, sample_idx):
    """Get data-coordinates to click on a browser trace at a given sample."""
    trace = fig.mne.traces[trace_idx]
    x = trace.get_xdata()[sample_idx]
    y = trace.get_ydata()[sample_idx]
    if hasattr(trace, "mapToScene"):  # pyqtgraph DataTrace (a QGraphicsItem)
        # can have a per-trace y-scaling transform that get_ydata() alone misses
        from pyqtgraph import Point

        scene_pt = trace.mapToScene(
            Point(trace.xData[sample_idx], trace.yData[sample_idx])
        )
        view_pt = fig.mne.viewbox.mapSceneToView(scene_pt)
        x, y = view_pt.x(), view_pt.y()
    return x, y


def test_plot_ica_components():
    """Test plotting of ICA solutions."""
    res = 8
    fast_test = {"res": res, "contours": 0, "sensors": False}
    raw = _get_raw()
    ica = ICA(noise_cov=read_cov(cov_fname), n_components=8, rng=0)
    ica_picks = _get_picks(raw)
    with pytest.warns(RuntimeWarning, match="(projection)|(unstable mixing matrix)"):
        ica.fit(raw, picks=ica_picks)

    for components in [0, [0], [0, 1], [0, 1] * 2, None]:
        ica.plot_components(
            components, image_interp="cubic", colorbar=True, **fast_test
        )
    plt.close("all")

    # TODO VERSION: non-GUI get_window_title() returned "image" before mpl 3.10.3
    if check_version("matplotlib", "3.10.3"):
        # window title shows the component range when picks are contiguous
        fig = ica.plot_components(None, **fast_test)
        assert fig.canvas.manager.get_window_title() == "Independent Components (0-7)"
        fig = ica.plot_components([3], **fast_test)  # single component
        assert fig.canvas.manager.get_window_title() == "Independent Components (3)"
        fig = ica.plot_components([0, 1] * 2, **fast_test)  # not contiguous
        assert fig.canvas.manager.get_window_title() == "Independent Components"
        plt.close("all")

    # test interactive mode (passing 'inst' arg)
    with catch_logging() as log:
        ica.plot_components(
            [0, 1],
            image_interp="cubic",
            inst=raw,
            res=16,
            verbose="debug",
            ch_type="grad",
        )
    log = log.getvalue()
    assert "grad data" in log
    assert "extrapolation mode local to mean" in log
    fig = plt.gcf()

    # test title click
    # ----------------
    lbl = fig.axes[1].get_label()
    ica_idx = int(lbl[-3:])
    titles = [ax.title for ax in fig.axes]
    title_pos_midpoint = (
        titles[1].get_window_extent().extents.reshape((2, 2)).mean(axis=0)
    )
    # first click adds to exclude
    _fake_click(fig, fig.axes[1], title_pos_midpoint, xform="pix")
    assert ica_idx in ica.exclude
    # clicking again removes from exclude
    _fake_click(fig, fig.axes[1], title_pos_midpoint, xform="pix")
    assert ica_idx not in ica.exclude

    # test topo click
    # ---------------
    _fake_click(fig, fig.axes[1], (0.0, 0.0), xform="data")

    c_fig = plt.gcf()
    labels = [ax.get_label() for ax in c_fig.axes]

    for label in ["topomap", "image", "erp", "spectrum", "variance"]:
        assert label in labels

    topomap_ax = c_fig.axes[labels.index("topomap")]
    title = topomap_ax.get_title()
    assert lbl.split(" ")[0] == title.split(" ")[0]

    # test provided axes
    _, ax = plt.subplots(1, 1)
    ica.plot_components(axes=ax, picks=0, **fast_test)
    _, ax = plt.subplots(2, 1)
    ica.plot_components(axes=ax, picks=[0, 1], **fast_test)
    _, ax = plt.subplots(2, 2)
    ica.plot_components(axes=ax, picks=[0, 1, 2, 3], **fast_test)
    _, ax = plt.subplots(3, 2)
    ica.plot_components(
        axes=ax, picks=[0, 1, 2, 3, 4, 5], nrows=2, ncols=2, **fast_test
    )

    ica.info = None
    with pytest.raises(RuntimeError, match="fit the ICA"):
        ica.plot_components(1, ch_type="mag")


@pytest.mark.slowtest
def test_plot_ica_properties_basic():
    """Test plotting of ICA properties."""
    raw = _get_raw(preload=True).crop(0, 5)
    raw.add_proj([], remove_existing=True)
    with raw.info._unlock():
        raw.info["highpass"] = 1.0  # fake high-pass filtering
    events = make_fixed_length_events(raw)
    picks = _get_picks(raw)[:6]
    pick_names = [raw.ch_names[k] for k in picks]
    raw.pick(pick_names)
    reject = dict(grad=4000e-13, mag=4e-12)

    epochs = Epochs(
        raw, events[:3], event_id, tmin, tmax, baseline=(None, 0), preload=True
    )

    ica = ICA(noise_cov=read_cov(cov_fname), n_components=2, max_iter=1, rng=0)
    with _record_warnings(), pytest.warns(RuntimeWarning, match="projection"):
        ica.fit(raw)

    # test _create_properties_layout
    fig, ax = _create_properties_layout()
    assert_equal(len(ax), 5)
    with pytest.raises(ValueError, match="specify both fig and figsize"):
        _create_properties_layout(figsize=(2, 2), fig=fig)

    topoargs = dict(topomap_args={"res": 4, "contours": 0, "sensors": False})
    with catch_logging() as log:
        ica.plot_properties(raw, picks=0, verbose="debug", **topoargs)
    log = log.getvalue()
    assert raw.ch_names[0] == "MEG 0113"
    assert "extrapolation mode local to mean" in log, log
    ica.plot_properties(epochs, picks=1, dB=False, plot_std=1.5, **topoargs)
    fig = ica.plot_properties(
        epochs,
        picks=1,
        image_args={"sigma": 1.5},
        topomap_args=dict(res=4, colorbar=True),
        psd_args={"fmax": 65.0},
        plot_std=False,
        log_scale=True,
        figsize=[4.5, 4.5],
        reject=reject,
    )[0]

    # test keypresses
    ax_labels = [ax.get_label() for ax in fig.axes]

    # test topomap change type
    ax = fig.axes[ax_labels.index("topomap")]
    assert ax.get_title() == "ICA001 (mag)"
    _fake_keypress(fig, "t")
    assert ax.get_title() == "ICA001 (grad)"
    _fake_keypress(fig, "t")
    assert ax.get_title() == "ICA001 (mag)"

    # test log scale
    ax = fig.axes[ax_labels.index("spectrum")]
    assert ax.get_xscale() == "log"
    _fake_keypress(fig, "l")
    assert ax.get_xscale() == "linear"
    _fake_keypress(fig, "l")
    assert ax.get_xscale() == "log"

    plt.close("all")

    with pytest.raises(TypeError, match="must be an instance"):
        ica.plot_properties(epochs, dB=list("abc"))
    with pytest.raises(TypeError, match="must be an instance"):
        ica.plot_properties(ica)
    with pytest.raises(TypeError, match="must be an instance"):
        ica.plot_properties([0.2])
    with pytest.raises(TypeError, match="must be an instance"):
        plot_ica_properties(epochs, epochs)
    with pytest.raises(TypeError, match="must be an instance"):
        ica.plot_properties(epochs, psd_args="not dict")
    with pytest.raises(TypeError, match="must be an instance"):
        ica.plot_properties(epochs, plot_std=[])

    fig, ax = plt.subplots(2, 3)
    ax = ax.ravel()[:-1]
    ica.plot_properties(epochs, picks=1, axes=ax, **topoargs)
    pytest.raises(TypeError, plot_ica_properties, epochs, ica, picks=[0, 1], axes=ax)
    pytest.raises(ValueError, ica.plot_properties, epochs, axes="not axes")
    plt.close("all")

    # Test merging grads.
    pick_names = raw.ch_names[:15:2] + raw.ch_names[1:15:2]
    raw = _get_raw(preload=True).pick(pick_names)
    raw.crop(0, 5)
    raw.info.normalize_proj()
    ica = ICA(rng=0, max_iter=1)
    with pytest.warns(UserWarning, match="did not converge"):
        ica.fit(raw)
    ica.plot_properties(raw)
    plt.close("all")

    # Test handling of zeros
    ica = ICA(rng=0, max_iter=1)
    epochs.pick(pick_names)
    with _record_warnings(), pytest.warns(UserWarning, match="did not converge"):
        ica.fit(epochs)
    epochs._data[0] = 0
    # Usually UserWarning: Infinite value .* for epo
    with _record_warnings():
        ica.plot_properties(epochs, **topoargs)
    plt.close("all")

    # Test Raw with annotations
    annot = Annotations(onset=[1], duration=[1], description=["BAD"])
    raw_annot = _get_raw(preload=True).set_annotations(annot).crop(0, 8)
    raw_annot.pick(np.arange(10))
    raw_annot.del_proj()

    with _record_warnings(), pytest.warns(UserWarning, match="did not converge"):
        ica.fit(raw_annot)
    # drop bad data segments
    fig = ica.plot_properties(raw_annot, picks=[0, 1], **topoargs)
    assert_equal(len(fig), 2)
    # don't drop
    ica.plot_properties(raw_annot, reject_by_annotation=False, **topoargs)

    # test fallback when ALL 2-second epoch windows are contaminated by annotations: one
    # bad segment per window so every epoch is dropped, but the inter-annotation gaps
    # stitch together to >= 2 s of clean data.
    annot_all_bad = Annotations(
        onset=[0.5, 2.5, 4.5, 6.5],
        duration=[1.0, 1.0, 1.0, 1.0],
        description=["BAD"] * 4,
    )
    raw_all_bad = _get_raw(preload=True).set_annotations(annot_all_bad).crop(0, 8)
    raw_all_bad.pick(np.arange(10))
    raw_all_bad.del_proj()
    fig = ica.plot_properties(raw_all_bad, picks=[0], **topoargs)
    assert_equal(len(fig), 1)


@pytest.mark.parametrize("kind", ["first", "last"])
def test_plot_ica_properties_reject(kind):
    """Check for gh-13879."""
    sfreq, n_epochs = 100.0, 5
    n_samples = int(sfreq * n_epochs * 2.0)  # 2s per segment
    rng = np.random.default_rng(0)
    n_channels = 3
    data = rng.uniform(-3e-6, 3e-6, size=(n_channels, n_samples))
    assert kind in ("first", "last")
    idx = 0 if kind == "first" else -1
    data[0, idx] = 1000e-6
    info = create_info(["Fz", "Cz", "C2"], sfreq, "eeg")
    raw = RawArray(data, info)
    raw.set_montage("spherical_1005")
    ica = ICA(
        n_components=2,
        rng=0,
        max_iter=1,
    )
    with (
        pytest.warns(RuntimeWarning, match="filtered"),
        pytest.warns(Warning, match="converge"),
        catch_logging(True) as log,
    ):
        ica.fit(raw, reject=dict(eeg=500e-6))
    log = log.getvalue()
    assert log.count("Artifact detected") == 1  # dropped one epoch
    figs = ica.plot_properties(raw, picks=[0], show=False)
    assert len(figs) == 1
    fig = figs[0]
    img_ax = fig.axes[1]
    img_ylim = img_ax.get_ylim()
    assert img_ylim[0] == -0.5
    assert img_ylim[1] == n_epochs + 0.5
    hist_ax = fig.axes[-1]
    var_ax = fig.axes[-2]
    min_hist = np.min(hist_ax.lines[0].get_ydata())
    assert min_hist > 0
    scatter_x, _ = var_ax.collections[0].get_offsets().data.T
    assert_array_equal(scatter_x, np.arange(n_epochs))
    with pytest.raises(RuntimeError, match="No clean"):
        ica.plot_properties(raw, reject=dict(eeg=1e-6))


def test_plot_ica_sources(raw_orig, browser_backend, monkeypatch):
    """Test plotting of ICA panel."""
    raw = raw_orig.copy().crop(0, 1)
    picks = _get_picks(raw)
    epochs = _get_epochs()
    raw.pick([raw.ch_names[k] for k in picks])
    ica_picks = pick_types(
        raw.info, meg=True, eeg=False, stim=False, ecg=False, eog=False, exclude="bads"
    )
    ica = ICA(n_components=2, rng=0)
    ica.fit(raw, picks=ica_picks)
    ica.exclude = [1]
    if sys.platform == "darwin":  # unknown transformation bug
        monkeypatch.setenv("MNE_BROWSE_RAW_SIZE", "20,20")
    fig = ica.plot_sources(raw)
    assert repr(fig).endswith(" | ICA of Raw, browsing 2 components, 1.0 s>")
    assert browser_backend._get_n_figs() == 1
    # change which component is in ICA.exclude (click data trace to remove
    # current one; click name to add other one)
    fig._redraw()
    assert_array_equal(ica.exclude, [1])
    assert fig.mne.info["bads"] == [ica._ica_names[1]]
    x, y = _trace_click_xy(fig, 1, 5)
    fig._fake_click((x, y), xform="data")  # exclude = []
    assert fig.mne.info["bads"] == []
    assert_array_equal(ica.exclude, [1])  # unchanged
    fig._click_ch_name(ch_index=0, button=1)  # exclude = [0]
    assert fig.mne.info["bads"] == [ica._ica_names[0]]
    assert_array_equal(ica.exclude, [1])
    fig._fake_keypress(fig.mne.close_key)
    fig._close_event()
    assert browser_backend._get_n_figs() == 0
    assert_array_equal(ica.exclude, [0])
    # test when picks does not include ica.exclude.
    ica.plot_sources(raw, picks=[1])
    assert browser_backend._get_n_figs() == 1
    browser_backend._close_all()

    # dtype can change int->np.int64 after load, test it explicitly
    ica.n_components_ = np.int64(ica.n_components_)

    # test clicks on y-label (need >2 secs for plot_properties() to work)
    long_raw = raw_orig.crop(0, 5)
    fig = ica.plot_sources(long_raw)
    assert browser_backend._get_n_figs() == 1
    fig._redraw()
    fig._click_ch_name(ch_index=0, button=3)
    assert len(fig.mne.child_figs) == 1
    assert browser_backend._get_n_figs() == 2
    # close child fig directly (workaround for mpl issue #18609)
    fig._fake_keypress("escape", fig=fig.mne.child_figs[0])
    assert browser_backend._get_n_figs() == 1
    # a second click must work too
    fig._click_ch_name(ch_index=1, button=3)
    assert browser_backend._get_n_figs() == 2
    fig._fake_keypress("escape", fig=fig.mne.child_figs[-1])
    assert browser_backend._get_n_figs() == 1
    fig._fake_keypress(fig.mne.close_key)
    assert browser_backend._get_n_figs() == 0
    del long_raw

    # test with annotations and a measurement date
    orig_annot = raw.annotations
    raw.set_annotations(Annotations([0.2], [0.1], "Test"))
    fig = ica.plot_sources(raw)
    if browser_backend.name == "matplotlib":
        assert len(fig.mne.ax_main.collections) == 1
        assert len(fig.mne.ax_hscroll.collections) == 1
    else:
        assert len(fig.mne.regions) == 1
        assert_allclose(fig.mne.regions[0].getRegion(), (0.2, 0.3))

    # test with annotations and no measurement date
    orig_meas_date = raw.info["meas_date"]
    raw.set_meas_date(None)
    assert raw.first_samp != 0
    raw.set_annotations(Annotations([0.2], [0.1], "Test"))
    fig = ica.plot_sources(raw)
    if browser_backend.name == "matplotlib":
        assert len(fig.mne.ax_main.collections) == 1
        assert len(fig.mne.ax_hscroll.collections) == 1
    else:
        assert len(fig.mne.regions) == 1
        assert_allclose(fig.mne.regions[0].getRegion(), (0.2, 0.3))

    raw.set_meas_date(orig_meas_date)
    raw.set_annotations(orig_annot)

    # test error handling
    raw_ = raw.copy().load_data()
    raw_.drop_channels("MEG 0113")
    with pytest.raises(ValueError, match="could not be picked"):
        ica.plot_sources(inst=raw_)
    epochs_ = epochs.copy().load_data()
    epochs_.drop_channels("MEG 0113")
    with pytest.raises(ValueError, match="could not be picked"):
        ica.plot_sources(inst=epochs_)
    del raw_
    del epochs_

    # test w/ epochs and evokeds
    ica.plot_sources(epochs)
    ica.plot_sources(epochs.average())
    evoked = epochs.average()
    ica.exclude = [0]
    fig = ica.plot_sources(evoked)
    # Test a click
    ax = fig.get_axes()[0]
    line = ax.lines[0]
    _fake_click(fig, ax, [line.get_xdata()[0], line.get_ydata()[0]], "data")
    _fake_click(fig, ax, [ax.get_xlim()[0], ax.get_ylim()[1]], "data")
    leg = ax.get_legend()
    assert len(leg.get_texts()) == len(ica.exclude) == 1
    plt.close("all")

    # test hover
    fig = ica.plot_sources(evoked)
    ax = fig.get_axes()[0]

    # check cursorline is created on hover
    assert not hasattr(ax, "_cursorline")
    _fake_click(fig, ax, (0.5, 0.5), kind="motion")
    assert hasattr(ax, "_cursorline")
    # use np.mean() because it is asymmetric
    assert_allclose(ax._cursorline.get_xdata()[0], np.mean(ax.get_xlim()))
    # check if text of channel name is displayed due to hover
    text = ax.texts[0]
    assert text.get_alpha() == 0.0
    trace = ax.get_lines()[0]  # pick the first trace (MEG 0111)
    x = trace.get_xdata()
    y = trace.get_ydata()
    i = len(x) // 2
    _fake_click(fig, ax, (x[i], y[i]), xform="data", kind="motion")
    assert text.get_alpha() == 1.0

    # test click
    assert not hasattr(ax, "_selectline")
    _fake_click(fig, ax, (0.5, 0.5), kind="press")
    assert hasattr(ax, "_selectline")
    assert_allclose(ax._selectline.get_xdata()[0], np.mean(ax.get_xlim()))

    _fake_click(fig, ax, (0.6, 0.5), kind="press")
    assert ax._selectline.get_xdata()[0] > np.mean(ax.get_xlim())

    # Test TimeChange event
    _fake_click(fig, ax, (0.5, 0.5), kind="press")
    assert_allclose(ax._selectline.get_xdata()[0], np.mean(ax.get_xlim()))

    ui_events.publish(fig, ui_events.TimeChange(time=0.1))
    assert_allclose(ax._selectline.get_xdata()[0], 0.1, atol=1e-8)

    plt.close("all")

    # Check if annotation filtering works - All annotations
    annot = Annotations([0.1, 0.3], [0.1, 0.1], ["test", "test2"])
    raw.set_annotations(annot)

    fig = ica.plot_sources(raw)

    assert fig.mne.visible_annotations["test"] and fig.mne.visible_annotations["test2"]

    # Check if annotation filtering works - filtering annotations
    # This should only make test2 visible and hide test
    fig = ica.plot_sources(raw, annotation_regex="2$")

    assert (
        not fig.mne.visible_annotations["test"] and fig.mne.visible_annotations["test2"]
    )

    # test passing psd_args argument
    ica.plot_sources(epochs, psd_args=dict(fmax=50))

    # plot with bad channels excluded
    ica.exclude = [0]
    ica.plot_sources(evoked)

    # regression test for `IndexError` when passing non-consecutive picks or consecutive
    # picks not including `0` (https://github.com/mne-tools/mne-python/pull/11808)
    ica.plot_sources(evoked, picks=1)

    # pretend find_bads_eog() yielded some results
    ica.labels_ = {"eog": [0], "eog/0/crazy-channel": [0]}
    ica.plot_sources(evoked)  # now with labels

    # pass an invalid inst
    with pytest.raises(ValueError, match="must be of Raw or Epochs type"):
        ica.plot_sources("meeow")


@pytest.mark.slowtest
def test_plot_ica_overlay():
    """Test plotting of ICA cleaning."""
    raw = _get_raw(preload=True)
    with raw.info._unlock():
        raw.info["highpass"] = 1.0  # fake high-pass filtering
    picks = _get_picks(raw)
    ica = ICA(noise_cov=read_cov(cov_fname), n_components=2, rng=0)
    # overlay plotting requires a fitted ICA
    with pytest.raises(RuntimeError, match="need to fit"):
        ica.plot_overlay(inst=raw)
    # can't use info.normalize_proj here because of how and when ICA and Epochs
    # objects do picking of Raw data
    with pytest.warns(RuntimeWarning, match="projection"):
        ica.fit(raw, picks=picks)
    # don't test raw, needs preload ...
    with pytest.warns(RuntimeWarning, match="projection"):
        ecg_epochs = create_ecg_epochs(raw, picks=picks)
    ica.plot_overlay(ecg_epochs.average())
    with pytest.warns(RuntimeWarning, match="projection"):
        eog_epochs = create_eog_epochs(raw, picks=picks)
    ica.plot_overlay(eog_epochs.average(), n_pca_components=2)
    pytest.raises(TypeError, ica.plot_overlay, raw[:2, :3][0])
    pytest.raises(TypeError, ica.plot_overlay, raw, exclude=2)
    pytest.raises(TypeError, ica.apply, raw.copy(), mode="browser")
    pytest.raises(ValueError, ica.plot_overlay, raw, mode="bad")
    with pytest.warns(FutureWarning, match="mode='browser'"):
        ica.plot_overlay(raw)
    ica.plot_overlay(raw, mode="static")

    # Interactive browser overlay (matplotlib backend), including un-preloaded Raw
    from mne.viz import use_browser_backend

    raw_unloaded = _get_raw(preload=False)
    with use_browser_backend("matplotlib"):
        fig_int = ica.plot_overlay(
            raw_unloaded, exclude=[0], start=1, stop=3, mode="browser", show=False
        )
        fig_flt = ica.plot_overlay(
            raw_unloaded, exclude=[0], start=1.0, stop=3.0, mode="browser", show=False
        )
        assert fig_flt.mne.overlay is not None
        assert len(fig_flt.mne.overlay_traces) == len(fig_flt.mne.picks)
        assert_allclose(
            fig_int.mne.overlay_traces[0].get_ydata(),
            fig_flt.mne.overlay_traces[0].get_ydata(),
        )
        # Scrolling beyond initial [start, stop] still matches expected ica.apply output
        fig_flt._fake_click((0.8, 0.5), ax=fig_flt.mne.ax_hscroll)
        assert fig_flt.mne.t_start > 3.0
        raw_expected = ica.apply(
            raw_unloaded.copy().load_data(), exclude=[0], verbose=False
        )
        fig_expected = raw_expected.plot(
            picks=picks,
            start=fig_flt.mne.t_start,
            duration=fig_flt.mne.duration,
            show=False,
        )
        assert_allclose(
            fig_flt.mne.overlay_traces[0].get_ydata(),
            fig_expected.mne.traces[0].get_ydata(),
        )
        # Last two samples at exact 100 Hz boundary succeed; single sample/NaN raise
        info_100 = raw_unloaded.copy().pick(picks).info
        info_100.normalize_proj()
        with info_100._unlock():
            info_100["sfreq"] = 100.0
        raw_100 = RawArray(
            np.random.default_rng(0).standard_normal((len(picks), 2000)) * 1e-12,
            info_100,
            verbose="error",
        )
        fig_end = ica.plot_overlay(
            raw_100, exclude=[0], start=19.98, mode="browser", show=False
        )
        assert fig_end.mne.data.shape[-1] == 2
        with pytest.raises(ValueError, match="fewer than two samples"):
            ica.plot_overlay(raw_100, start=19.99, mode="browser")
        with pytest.raises(ValueError, match="finite"):
            ica.plot_overlay(raw_100, start=np.nan, mode="browser")
        with pytest.raises(ValueError, match="finite"):
            ica.plot_overlay(raw_100, start=0.0, stop=np.nan, mode="browser")
        with pytest.raises(ValueError, match="greater than start"):
            ica.plot_overlay(raw_unloaded, start=2.0, stop=2.0, mode="browser")
        with pytest.raises(ValueError, match="within"):
            ica.plot_overlay(raw_unloaded, start=999.0, mode="browser")
        import mne.viz._mpl_figure as mpl_fig

        old_sup = mpl_fig._SUPPORTS_OVERLAY
        mpl_fig._SUPPORTS_OVERLAY = False
        try:
            with pytest.raises(NotImplementedError, match="use_browser_backend"):
                ica.plot_overlay(raw_unloaded, mode="browser")
        finally:
            mpl_fig._SUPPORTS_OVERLAY = old_sup
        plt.close("all")

    # smoke test for CTF
    raw = read_raw_fif(raw_ctf_fname)
    raw.apply_gradient_compensation(3)
    with raw.info._unlock():
        raw.info["highpass"] = 1.0  # fake high-pass filtering
    picks = pick_types(raw.info, meg=True, ref_meg=False)
    ica = ICA(
        n_components=2,
        rng=0,
    )
    ica.fit(raw, picks=picks)
    ica.plot_overlay(make_fixed_length_epochs(raw, duration=1.0).average())


def _get_geometry(fig):
    try:
        return fig.axes[0].get_subplotspec().get_geometry()  # pragma: no cover
    except AttributeError:  # MPL < 3.4 (probably)
        return fig.axes[0].get_geometry()  # pragma: no cover


def test_plot_ica_scores():
    """Test plotting of ICA scores."""
    raw = _get_raw()
    picks = _get_picks(raw)
    ica = ICA(noise_cov=read_cov(cov_fname), n_components=2, rng=0)
    with pytest.warns(RuntimeWarning, match="projection"):
        ica.fit(raw, picks=picks)
    ica.plot_scores([0.3, 0.2], axhline=[0.1, -0.1], figsize=(6.4, 2.7))
    ica.plot_scores([[0.3, 0.2], [0.3, 0.2]], axhline=[0.1, -0.1])

    # check labels
    ica.labels_ = dict()
    ica.labels_["eog"] = 0
    ica.labels_["ecg"] = 1
    ica.plot_scores([0.3, 0.2], axhline=[0.1, -0.1], labels="eog")
    ica.plot_scores([0.3, 0.2], axhline=[0.1, -0.1], labels="ecg")
    ica.labels_["eog/0/foo"] = 0
    ica.labels_["ecg/1/bar"] = 0
    ica.plot_scores([0.3, 0.2], axhline=[0.1, -0.1], labels="foo")
    ica.plot_scores([0.3, 0.2], axhline=[0.1, -0.1], labels="eog")
    ica.plot_scores([0.3, 0.2], axhline=[0.1, -0.1], labels="ecg")

    # check setting number of columns
    fig = ica.plot_scores([[0.3, 0.2], [0.3, 0.2], [0.3, 0.2]], axhline=[0.1, -0.1])
    assert 2 == _get_geometry(fig)[1]
    fig = ica.plot_scores([[0.3, 0.2], [0.3, 0.2]], axhline=[0.1, -0.1], n_cols=1)
    assert 1 == _get_geometry(fig)[1]

    # only use 1 column (even though 2 were requested)
    fig = ica.plot_scores([0.3, 0.2], axhline=[0.1, -0.1], n_cols=2)
    assert 1 == _get_geometry(fig)[1]

    with pytest.raises(ValueError, match="Need as many"):
        ica.plot_scores([0.3, 0.2], axhline=[0.1, -0.1], labels=["one", "one-too-many"])
    with pytest.raises(ValueError, match="The length of"):
        ica.plot_scores([0.2])


def test_plot_instance_components(browser_backend):
    """Test plotting of components as instances of raw and epochs."""
    raw = _get_raw()
    picks = _get_picks(raw)
    ica = ICA(noise_cov=read_cov(cov_fname), n_components=2, rng=0)
    with pytest.warns(RuntimeWarning, match="projection"):
        ica.fit(raw, picks=picks)
    ica.exclude = [0]
    fig = ica.plot_sources(raw, title="Components")
    keys = (
        "home",
        "home",
        "end",
        "down",
        "up",
        "right",
        "left",
        "-",
        "+",
        "=",
        "d",
        "d",
        "pageup",
        "pagedown",
        "z",
        "z",
        "s",
        "s",
        "b",
    )
    for key in keys:
        fig._fake_keypress(key)
    x = fig.mne.traces[0].get_xdata()[0]
    y = fig.mne.traces[0].get_ydata()[0]
    fig._fake_click((x, y), xform="data")
    fig._click_ch_name(ch_index=0, button=1)
    fig._fake_keypress("escape")
    browser_backend._close_all()

    epochs = _get_epochs()
    fig = ica.plot_sources(epochs, title="Components")
    for key in keys:
        fig._fake_keypress(key)
    # Test a click
    x = fig.mne.traces[0].get_xdata()[0]
    y = fig.mne.traces[0].get_ydata()[0]
    fig._fake_click((x, y), xform="data")
    fig._click_ch_name(ch_index=0, button=1)
    fig._fake_keypress("escape")


@pytest.mark.slowtest
@pytest.mark.filterwarnings("ignore:.*did not converge.*:")
@testing.requires_testing_data
def test_plot_components_opm():
    """Test for gh-12934."""
    evoked = read_evokeds(opm_fname, kind="average")[0]
    ica = ICA(max_iter=1, rng=0, n_components=10)
    ica.fit(RawArray(evoked.data, evoked.info), picks="mag", verbose="error")
    fig = ica.plot_components()
    # Biaxial OPM overlaps render grouped radial+tangential maps.
    assert len(fig.axes) == 20


@pytest.mark.slowtest
@pytest.mark.filterwarnings(
    "ignore:FastICA did not converge.*:sklearn.exceptions.ConvergenceWarning"
)
def test_plot_components_opm_triaxial(triaxial_raw):
    """Test OPM component topomaps with colocated triaxial channels."""
    ica = ICA(max_iter=1, rng=0, n_components=3)
    ica.fit(triaxial_raw, picks="mag", verbose="error")
    fig = ica.plot_components()
    assert len(fig.axes) == 6
