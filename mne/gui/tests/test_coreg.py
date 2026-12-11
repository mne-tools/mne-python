# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import os
import queue
import shutil
import threading
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import mne
from mne._fiff.constants import FIFF
from mne.channels import DigMontage
from mne.coreg import Coregistration
from mne.datasets import testing
from mne.io import read_fiducials, read_info
from mne.utils import catch_logging, get_config
from mne.viz import _3d

data_path = testing.data_path(download=False)
raw_path = data_path / "MEG" / "sample" / "sample_audvis_trunc_raw.fif"
fname_trans = data_path / "MEG" / "sample" / "sample_audvis_trunc-trans.fif"
subjects_dir = data_path / "subjects"
ctf_raw_path = data_path / "CTF" / "catch-alp-good-f.ds"
nirx_15_0_raw_path = (
    data_path / "NIRx" / "nirscout" / "nirx_15_0_recording" / "NIRS-2019-10-27_003.hdr"
)
nirsport2_raw_path = (
    data_path / "NIRx" / "nirsport_v2" / "aurora_2021_9" / "2021-10-01_002_config.hdr"
)
snirf_nirsport2_raw_path = (
    data_path / "SNIRF" / "NIRx" / "NIRSport2" / "1.0.3" / "2021-05-05_001.snirf"
)
# PyVista <-> NumPy 2.4 dev (https://github.com/pyvista/pyvista/issues/8484)
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:Setting the dtype on a NumPy array.*:DeprecationWarning"
    ),
]

pytest.importorskip("nibabel")


def _raise_scale_mri(**kwargs):
    """Make scale_mri fail, to check that the reason gets logged."""
    raise RuntimeError("not today")


def test_coreg_worker_survives_failing_job():
    """Test that a failing job does not kill the worker thread."""
    from mne.gui._coreg import CoregistrationUI, _WorkerData

    job_queue = queue.Queue()
    finished = threading.Event()
    jobs = dict(bad=_raise_scale_mri, good=finished.set)
    thread = threading.Thread(
        target=CoregistrationUI._run_worker,  # does not use self
        args=(None, job_queue, jobs),
        daemon=True,
    )
    thread.start()
    with catch_logging() as log:
        job_queue.put(_WorkerData("bad", None))
        job_queue.put(_WorkerData("good", None))
        assert finished.wait(timeout=10), "worker died on the failing job"
    assert "RuntimeError: not today" in log.getvalue()


def test_coreg_distance_and_fit_quality_helpers():
    """Test the small, renderer-free helpers backing the coreg GUI's dock UI."""
    from mne.gui._coreg import (
        _HSP_INSIDE_COLOR,
        _HSP_OUTSIDE_COLOR,
        _convert_distance,
        _fit_quality,
    )

    # unit conversion is exact and round-trips
    assert_allclose(_convert_distance(15.0, "mm", "cm"), 1.5)
    assert_allclose(_convert_distance(1.5, "cm", "mm"), 15.0)
    assert_allclose(_convert_distance(0.015, "m", "mm"), 15.0)
    assert_allclose(_convert_distance(15.0, "mm", "m"), 0.015)
    assert_allclose(_convert_distance(15.0, "mm", "mm"), 15.0)

    # fit-quality thresholds (heuristic, see _fit_quality's docstring)
    assert _fit_quality(5.0)[0] == "Good"
    assert _fit_quality(5.01)[0] == "Fair"
    assert _fit_quality(10.0)[0] == "Fair"
    assert _fit_quality(10.01)[0] == "Poor"

    # colorblind-safe HSP colors are distinct from each other and from the
    # shared mne.viz default (white outside / darkslategray inside)
    assert _HSP_OUTSIDE_COLOR != _HSP_INSIDE_COLOR
    assert _HSP_OUTSIDE_COLOR != (1.0, 1.0, 1.0)
    for color in (_HSP_OUTSIDE_COLOR, _HSP_INSIDE_COLOR):
        assert len(color) == 3
        assert all(0.0 <= c <= 1.0 for c in color)


class TstVTKPicker:
    """Class to test cell picking."""

    def __init__(self, mesh, cell_id, event_pos):
        self.mesh = mesh
        self.cell_id = cell_id
        self.event_pos = event_pos

    def GetCellId(self):
        """Return the picked cell."""
        return self.cell_id

    def GetDataSet(self):
        """Return the picked mesh."""
        return self.mesh

    def GetPickPosition(self):
        """Return the picked position."""
        vtk_cell = self.mesh.GetCell(self.cell_id)
        return self.mesh.points[vtk_cell.GetPointId(0)]

    def GetEventPosition(self):
        """Return event position."""
        return self.event_pos


@pytest.mark.slowtest
@testing.requires_testing_data
@pytest.mark.parametrize(
    "inst_path",
    (
        raw_path,
        "gen_montage",
        ctf_raw_path,
        nirx_15_0_raw_path,
        nirsport2_raw_path,
        snirf_nirsport2_raw_path,
    ),
)
def test_coreg_gui_pyvista_file_support(
    inst_path, tmp_path, renderer_interactive_pyvistaqt
):
    """Test reading supported files."""
    from mne.gui import coregistration

    if inst_path == "gen_montage":
        # generate a montage fig to use as inst.
        tmp_info = read_info(raw_path)
        eeg_chans = []
        for pt in tmp_info["dig"]:
            if pt["kind"] == FIFF.FIFFV_POINT_EEG:
                eeg_chans.append(f"EEG {pt['ident']:03d}")

        dig = DigMontage(dig=tmp_info["dig"], ch_names=eeg_chans)
        inst_path = tmp_path / "tmp-dig.fif"
        dig.save(inst_path)

    if inst_path == ctf_raw_path:
        ctx = pytest.warns(RuntimeWarning, match="MEG ref channel RMSP")
    elif inst_path == snirf_nirsport2_raw_path:  # TODO: This is maybe a bug?
        ctx = pytest.warns(RuntimeWarning, match='assuming "head"')
    else:
        ctx = nullcontext()
    with ctx:
        coreg = coregistration(
            inst=inst_path, subject="sample", subjects_dir=subjects_dir
        )
    coreg._accept_close_event = True
    coreg.close()


@pytest.mark.slowtest
@testing.requires_testing_data
def test_coreg_gui_pyvista_basic(tmp_path, monkeypatch, renderer_interactive_pyvistaqt):
    """Test that using CoregistrationUI matches mne coreg."""
    from mne.gui import coregistration

    config = get_config()
    # the sample subject in testing has MRI fids
    assert (subjects_dir / "sample" / "bem" / "sample-fiducials.fif").is_file()

    # Use a minimal, writable copy of the subject so that we can save a scaled
    # anatomy below without scaling all of the (unused) src and BEM files
    tmp_subjects_dir = tmp_path / "subjects"
    for name in (
        "bem/sample-fiducials.fif",
        "bem/outer_skin.surf",  # low-res head
        "bem/sample-head-dense.fif",  # high-res head
        "mri/T1.mgz",
    ):
        dest = tmp_subjects_dir / "sample" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(subjects_dir / "sample" / name, dest)
    tmp_fid_fname = tmp_subjects_dir / "sample" / "bem" / "sample-fiducials.fif"

    coreg = coregistration(
        subject="sample", subjects_dir=tmp_subjects_dir, trans=fname_trans
    )
    assert coreg._lock_fids
    assert coreg._trans_file == fname_trans
    coreg._reset_fiducials()
    from qtpy.QtWidgets import QFileDialog

    assert coreg._widgets["info_file_field"].get_value() == ""
    starts = list()
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda **kw: (starts.append(kw["directory"]) or "", ""),
    )
    coreg._widgets["save_trans"].set_value(None)  # canceled
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda **kw: (starts.append(kw["directory"]) or str(raw_path), ""),
    )
    coreg._widgets["info_file"].set_value(None)
    assert coreg._widgets["info_file_field"].get_value() == str(raw_path)
    assert coreg._info_file == raw_path
    coreg._save_trans(tmp_path / "test-trans.fif")
    coreg._widgets["save_trans"].set_value(None)
    other_subjects_dir = tmp_path / "other_subjects"
    shutil.copytree(tmp_subjects_dir / "sample", other_subjects_dir / "sample2")
    other_bem_dir = other_subjects_dir / "sample2" / "bem"
    (other_bem_dir / "sample-fiducials.fif").rename(
        other_bem_dir / "sample2-fiducials.fif"
    )
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        lambda **kw: starts.append(kw["directory"]) or str(other_subjects_dir),
    )
    coreg._widgets["subjects_dir"].set_value(None)
    assert coreg._widgets["subjects_dir_field"].get_value() == str(other_subjects_dir)
    subject_box = coreg._widgets["subject"]._widget
    assert [subject_box.itemText(i) for i in range(subject_box.count())] == ["sample2"]
    assert coreg._subject == subject_box.currentText() == "sample2"
    coreg._widgets["info_file"].set_value(None)
    # the M/EEG (info, trans) and MRI (subjects) dialogs each stay on their side
    # (the trans dialogs start at the last trans file itself, to suggest its name)
    meg_dir = str(fname_trans.parent)
    new_trans = str(tmp_path / "test-trans.fif")
    want = [str(fname_trans), meg_dir, new_trans, str(tmp_subjects_dir), meg_dir]
    assert starts == want
    coreg.close()

    # a trans path that does not exist yet is used as the default path for saving
    new_trans = tmp_path / "new-trans.fif"
    coreg = coregistration(
        subject="sample", subjects_dir=tmp_subjects_dir, trans=new_trans
    )
    assert coreg._trans_file == new_trans
    assert_allclose(coreg.coreg.trans["trans"], np.eye(4))
    coreg._save_trans(new_trans)
    assert new_trans.is_file()
    coreg.close()

    # make it always log the distances
    monkeypatch.setattr(_3d.logger, "info", _3d.logger.warning)
    with catch_logging() as log:
        coreg = coregistration(
            inst=raw_path,
            subject="sample",
            head_high_res=False,  # for speed
            subjects_dir=tmp_subjects_dir,
            verbose="debug",
        )
    log = log.getvalue()
    assert "Total 16/78 points inside the surface" in log
    coreg._set_fiducials_file(tmp_fid_fname)
    assert coreg._fiducials_file == str(tmp_fid_fname)

    # fitting (with scaling)
    assert not coreg._mri_scale_modified
    coreg._reset()
    coreg._reset_fitting_parameters()
    coreg._set_scale_mode("uniform")
    coreg._fits_fiducials()
    assert_allclose(
        coreg.coreg._scale, np.array([97.46, 97.46, 97.46]) * 1e-2, atol=1e-3
    )
    shown_scale = [coreg._widgets[f"s{x}"].get_value() for x in "XYZ"]
    assert_allclose(shown_scale, coreg.coreg._scale * 100, atol=1e-2)
    coreg._set_icp_fid_match("nearest")
    coreg._set_scale_mode("3-axis")
    coreg._fits_icp()
    assert_allclose(
        coreg.coreg._scale, np.array([104.43, 101.47, 125.78]) * 1e-2, atol=1e-3
    )
    shown_scale = [coreg._widgets[f"s{x}"].get_value() for x in "XYZ"]
    assert_allclose(shown_scale, coreg.coreg._scale * 100, atol=1e-2)
    coreg._set_scale_mode("None")
    coreg._set_icp_fid_match("matched")
    assert coreg._mri_scale_modified

    # unlock fiducials
    assert coreg._lock_fids
    coreg._set_lock_fids(False)
    assert not coreg._lock_fids

    # picking
    assert not coreg._mri_fids_modified
    vtk_picker = TstVTKPicker(coreg._surfaces["head"], 0, (0, 0))
    coreg._on_mouse_move(vtk_picker, None)
    coreg._on_button_press(vtk_picker, None)
    coreg._on_pick(vtk_picker, None)
    coreg._on_button_release(vtk_picker, None)
    coreg._on_pick(vtk_picker, None)  # also pick when locked
    assert coreg._mri_fids_modified

    # lock fiducials
    coreg._set_lock_fids(True)
    assert coreg._lock_fids

    # fitting (no scaling)
    assert coreg._nasion_weight == 10.0
    coreg._set_point_weight(11.0, "nasion")
    assert coreg._nasion_weight == 11.0
    coreg._fit_fiducials()
    with catch_logging() as log:
        coreg._redraw()  # actually emit the log
    log = log.getvalue()
    assert "Total 6/78 points inside the surface" in log
    with catch_logging() as log:
        coreg._fit_icp()
        coreg._redraw()
    log = log.getvalue()
    assert "Total 38/78 points inside the surface" in log
    assert coreg.coreg._extra_points_filter is None
    coreg._omit_hsp()
    with catch_logging() as log:
        coreg._redraw()
    log = log.getvalue()
    assert "Total 29/53 points inside the surface" in log
    assert coreg.coreg._extra_points_filter is not None
    coreg._reset_omit_hsp_filter()
    with catch_logging() as log:
        coreg._redraw()
    log = log.getvalue()
    assert "Total 38/78 points inside the surface" in log
    assert coreg.coreg._extra_points_filter is None

    assert coreg._grow_hair == 0
    coreg._fit_fiducials()  # go back to few inside to start
    with catch_logging() as log:
        coreg._redraw()
    log = log.getvalue()
    assert "Total 6/78 points inside the surface" in log
    norm = np.linalg.norm(coreg._head_geo["rr"])  # what's used for inside
    assert_allclose(norm, 5.949288, atol=1e-3)
    coreg._set_grow_hair(20.0)
    with catch_logging() as log:
        coreg._redraw()
    assert coreg._grow_hair == 20.0
    norm = np.linalg.norm(coreg._head_geo["rr"])
    assert_allclose(norm, 6.555220, atol=1e-3)  # outward
    log = log.getvalue()
    assert "Total 8/78 points inside the surface" in log  # more outside now

    coreg._set_grow_hair(5.0)
    assert coreg._grow_hair == 5.0
    assert coreg._distance_unit == "mm"
    assert coreg._widgets["grow_hair_label"].get_value() == "Grow Hair (mm)"
    coreg._set_distance_unit("cm")
    assert coreg._widgets["grow_hair_label"].get_value() == "Grow Hair (cm)"
    assert_allclose(coreg._widgets["grow_hair"].get_value(), 0.5, atol=1e-6)
    coreg._set_grow_hair(0.5)  # same 5 mm value, just re-entered in cm
    assert_allclose(coreg._grow_hair, 5.0)  # always stored internally in mm
    coreg._set_distance_unit("mm")
    assert coreg._widgets["grow_hair_label"].get_value() == "Grow Hair (mm)"
    assert_allclose(coreg._widgets["grow_hair"].get_value(), 5.0)

    # fit-quality badge: a colored HTML span embedded in the RMS label
    fit_label_html = coreg._widgets["fit_label"].get_value()
    assert "<span style=" in fit_label_html
    assert any(word in fit_label_html for word in ("Good", "Fair", "Poor"))

    # stopping ICP (Stop button / Esc) after the first iteration
    assert not coreg._widgets["stop_icp"].is_enabled()
    process_events = coreg._renderer._process_events

    def _press_stop():
        assert coreg._widgets["stop_icp"].is_enabled()
        coreg._stop_icp()
        process_events()

    monkeypatch.setattr(coreg._renderer, "_process_events", _press_stop)
    coreg._fit_icp()
    monkeypatch.setattr(coreg._renderer, "_process_events", process_events)
    assert "stopped after 1 iteration " in coreg._widgets["status_message"].get_value()
    assert not coreg._widgets["stop_icp"].is_enabled()
    assert coreg._widgets["status_progress"].get_value() == 1  # where it stopped
    # toolbar (interface toggle, help) and the head shape point checkbox
    coreg._save_screenshot(tmp_path / "coreg.png")
    assert (tmp_path / "coreg.png").is_file()
    coreg._toggle_interface()
    assert not coreg._interface_visible
    coreg._toggle_interface()
    assert coreg._interface_visible
    coreg._widgets["head_shape_points"].set_value(False)
    assert not coreg._head_shape_points
    coreg._widgets["head_shape_points"].set_value(True)
    assert coreg._head_shape_points
    coreg._show_help()
    assert coreg._help_canvas.isVisible()
    coreg._help_canvas.hide()

    # visualization
    assert not coreg._helmet
    assert coreg._actors["helmet"] is None
    coreg._set_helmet(True)
    assert coreg._eeg_channels
    coreg._set_eeg_channels(False)
    assert not coreg._eeg_channels
    assert coreg._helmet
    with catch_logging() as log:
        coreg._redraw(verbose="debug")
    log = log.getvalue()
    assert "Drawing helmet" in log
    coreg._set_point_weight(1.0, "nasion")
    coreg._fit_fiducials()
    with catch_logging() as log:
        coreg._redraw(verbose="debug")
    log = log.getvalue()
    assert "Drawing helmet" in log
    assert not coreg._meg_channels
    assert coreg._actors["helmet"] is not None
    # TODO: Someday test our file dialogs like:
    # coreg._widgets["save_trans"].widget.click()
    assert len(coreg._actors["sensors"]) == 0
    coreg._set_meg_channels(True)
    assert coreg._meg_channels
    with catch_logging() as log:
        coreg._redraw(verbose="debug")
    assert "Drawing meg sensors" in log.getvalue()
    assert coreg._actors["helmet"] is not None
    # coil surfaces sharing a shape are GPU-instanced into a single
    # mesh/actor; this Neuromag sample dataset has 2 distinct MEG coil
    # shapes (magnetometer + planar gradiometer)
    assert len(coreg._actors["sensors"]) == 2
    assert coreg._orient_glyphs
    assert coreg._scale_by_distance
    assert coreg._mark_inside
    assert_allclose(
        coreg._head_opacity, float(config.get("MNE_COREG_HEAD_OPACITY", "0.8"))
    )
    assert coreg._hpi_coils
    assert coreg._head_shape_points
    assert coreg._scale_mode == "None"
    assert coreg._icp_fid_match == "matched"
    assert coreg._head_resolution is False

    assert coreg._trans_modified
    tmp_trans = tmp_path / "tmp-trans.fif"
    coreg._save_trans(tmp_trans)
    assert not coreg._trans_modified
    assert tmp_trans.is_file()

    # save a scaled anatomy; the MRI fiducials moved by the picking above were
    # never written to disk, so this also checks that the current (in-GUI) ones
    # are what get scaled and saved
    assert coreg._mri_fids_modified
    subject_to = "sample_scaled"
    # scaling onto the source subject would delete it, so it must be refused
    coreg._set_subject_to("sample")
    assert not coreg._widgets["save_subject"].is_enabled()
    coreg._set_scale_mode("uniform")
    coreg._fits_fiducials()
    want = coreg.coreg.fiducials.dig[1]["r"] * coreg.coreg._scale
    coreg._set_subject_to(subject_to)
    assert coreg._widgets["save_subject"].is_enabled()
    with catch_logging() as log:
        coreg._save_subject()
    log = log.getvalue()
    assert "Error scaling" not in log, log
    assert (tmp_subjects_dir / subject_to / "mri" / "T1.mgz").is_file()
    fids, _ = read_fiducials(
        tmp_subjects_dir / subject_to / "bem" / f"{subject_to}-fiducials.fif"
    )
    assert_allclose(fids[1]["r"], want, atol=1e-6)

    # and when scaling fails, the log should say why -- and not claim success
    monkeypatch.setattr("mne.gui._coreg.scale_mri", _raise_scale_mri)
    coreg._set_subject_to("sample_scaled_2")
    coreg._mri_scale_modified = True
    with catch_logging() as log:
        coreg._save_subject()
    log = log.getvalue()
    assert "Error scaling sample_scaled_2" in log
    assert "RuntimeError: not today" in log
    assert "Failed!" in log
    assert "Done!" not in log
    assert coreg._mri_scale_modified  # so closing still warns it wasn't saved

    # first, disable auto cleanup
    coreg._renderer._window_close_disconnect(after=True)
    # test _close_callback()
    coreg._renderer._process_events()
    assert coreg._mri_fids_modified  # should prompt
    assert coreg._renderer.plotter.app_window.children() is not None
    assert "close_dialog" not in coreg._widgets
    assert not coreg._renderer.plotter._closed
    assert coreg._accept_close_event
    # make sure it's ignored (PySide6 causes problems here and doesn't wait)
    coreg._accept_close_event = False
    coreg.close()
    assert not coreg._renderer.plotter._closed
    coreg._widgets["close_dialog"].trigger("Discard")  # do not save
    coreg.close()
    assert coreg._renderer.plotter._closed
    coreg._clean()  # finally, cleanup internal structures
    assert coreg._renderer is None

    # Coregistration instance should survive
    assert isinstance(coreg.coreg, Coregistration)


@pytest.mark.slowtest
@testing.requires_testing_data
def test_fullscreen(renderer_interactive_pyvistaqt):
    """Test fullscreen mode and an explicit theme."""
    from mne.gui import coregistration

    # Fullscreen mode
    coreg = coregistration(
        subject="sample", subjects_dir=subjects_dir, fullscreen=True, theme="dark"
    )
    assert coreg._renderer._window._mne_theme == "dark"
    coreg._accept_close_event = True
    coreg.close()


@pytest.mark.slowtest
@testing.requires_testing_data
def test_coreg_gui_scraper(tmp_path, renderer_interactive_pyvistaqt):
    """Test the scrapper for the coregistration GUI."""
    pytest.importorskip("sphinx_gallery")
    from mne.gui import coregistration

    coreg = coregistration(
        subject="sample", subjects_dir=subjects_dir, trans=fname_trans
    )
    (tmp_path / "_images").mkdir()
    image_path = tmp_path / "_images" / "temp.png"
    gallery_conf = dict(builder_name="html", src_dir=tmp_path)
    block_vars = dict(
        example_globals=dict(gui=coreg), image_path_iterator=iter([str(image_path)])
    )
    assert not image_path.is_file()
    assert not getattr(coreg, "_scraped", False)
    mne.gui._GUIScraper()(None, block_vars, gallery_conf)
    assert image_path.is_file()
    assert coreg._scraped


@pytest.mark.slowtest
@testing.requires_testing_data
def test_coreg_gui_notebook(renderer_notebook, nbexec):
    """Test the coregistration UI in a notebook."""
    import pytest

    import mne
    from mne.datasets import testing
    from mne.gui import coregistration

    mne.viz.set_3d_backend("notebook")  # set the 3d backend
    with pytest.MonkeyPatch().context() as mp:
        mp.delenv("_MNE_FAKE_HOME_DIR")
        data_path = testing.data_path(download=False)
    subjects_dir = data_path / "subjects"
    coregistration(subject="sample", subjects_dir=subjects_dir)


@pytest.mark.slowtest
def test_no_sparse_head(subjects_dir_tmp, renderer_interactive_pyvistaqt, monkeypatch):
    """Test mne.gui.coregistration with no sparse head."""
    from mne.gui import coregistration

    subjects_dir_tmp = Path(subjects_dir_tmp)
    subject = "sample"
    out_rr, out_tris = mne.read_surface(
        subjects_dir_tmp / subject / "bem" / "outer_skin.surf"
    )
    for head in ("sample-head.fif", "outer_skin.surf"):
        os.remove(subjects_dir_tmp / subject / "bem" / head)
    # Avoid actually doing the decimation (it's slow)
    monkeypatch.setattr(
        mne.coreg, "decimate_surface", lambda rr, tris, n_triangles: (out_rr, out_tris)
    )
    with pytest.warns(RuntimeWarning, match="No low-resolution head found"):
        coreg = coregistration(
            inst=raw_path, subject=subject, subjects_dir=subjects_dir_tmp
        )
    coreg.close()


def test_splash_closed(tmp_path, renderer_interactive_pyvistaqt):
    """Test that the splash closes on error."""
    from mne.gui import coregistration

    with pytest.raises(RuntimeError, match="No standard head model"):
        coregistration(subjects_dir=tmp_path, subject="fsaverage")
