#
# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import os
import platform
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib import image
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.testing import assert_allclose, assert_array_equal

from mne import (
    Dipole,
    MixedSourceEstimate,
    SourceEstimate,
    VolSourceEstimate,
    create_info,
    pick_types_forward,
    read_cov,
    read_evokeds,
    read_forward_solution,
    read_source_estimate,
    vertex_to_mni,
    write_surface,
)
from mne.channels import make_dig_montage
from mne.datasets import testing
from mne.gui import coregistration, dipolefit
from mne.io import read_info
from mne.label import read_label
from mne.minimum_norm import apply_inverse, make_inverse_operator
from mne.report import Report
from mne.source_estimate import _BaseSourceEstimate
from mne.source_space import read_source_spaces, setup_volume_source_space
from mne.utils import catch_logging, check_version
from mne.viz import close_3d_figure, ui_events
from mne.viz._brain import Brain, LayeredMesh, _BrainScraper, _LinkViewer
from mne.viz._brain._brain import _auto_scalar_bar_fmt
from mne.viz._brain.colormap import calculate_lut
from mne.viz.utils import _get_cmap

data_path = testing.data_path(download=False)
subject = "sample"
subjects_dir = data_path / "subjects"
sample_dir = data_path / "MEG" / "sample"
fname_raw_testing = sample_dir / "sample_audvis_trunc_raw.fif"
fname_trans = sample_dir / "sample_audvis_trunc-trans.fif"
fname_stc = sample_dir / "sample_audvis_trunc-meg"
fname_label = sample_dir / "labels" / "Vis-lh.label"
fname_label2 = sample_dir / "labels" / "Vis-rh.label"
fname_cov = sample_dir / "sample_audvis_trunc-cov.fif"
fname_evoked = sample_dir / "sample_audvis_trunc-ave.fif"
fname_fwd = sample_dir / "sample_audvis_trunc-meg-eeg-oct-4-fwd.fif"
src_fname = subjects_dir / subject / "bem" / "sample-oct-6-src.fif"

pytest.importorskip("nibabel")


class _Collection:
    def __init__(self, actors):
        self._actors = actors

    def GetNumberOfItems(self):
        return len(self._actors)

    def GetItemAsObject(self, ii):
        return self._actors[ii]


class TstVTKPicker:
    """Class to test cell picking."""

    def __init__(self, mesh, cell_id, hemi, brain):
        self.mesh = mesh
        self.cell_id = cell_id
        self.point_id = None
        self.hemi = hemi
        self.brain = brain
        self._actors = ()

    def GetCellId(self):
        """Return the picked cell."""
        return self.cell_id

    def GetDataSet(self):
        """Return the picked mesh."""
        return self.mesh

    def GetMapper(self):
        """Return the picked mapper."""
        return None

    def GetPickPosition(self):
        """Return the picked position."""
        if self.hemi == "vol":
            self.point_id = self.cell_id
            return self.brain._data.hemis["vol"].grid_coords[self.cell_id]
        else:
            vtk_cell = self.mesh.GetCell(self.cell_id)
            cell = [
                vtk_cell.GetPointId(point_id)
                for point_id in range(vtk_cell.GetNumberOfPoints())
            ]
            self.point_id = cell[0]
            return self.mesh.points[self.point_id]

    def GetProp3Ds(self):
        """Return all picked Prop3Ds."""
        return _Collection(self._actors)

    def GetRenderer(self):
        """Return the "renderer"."""
        return self  # set this to also be the renderer and active camera

    GetActiveCamera = GetRenderer

    def GetPosition(self):
        """Return the position."""
        return np.array(self.GetPickPosition()) - (0, 0, 100)


def test_layered_mesh(renderer_interactive_pyvistaqt):
    """Test management of scalars/colormap overlay."""
    mesh = LayeredMesh(
        renderer=renderer_interactive_pyvistaqt._get_renderer(size=(300, 300)),
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]),
        triangles=np.array([[0, 1, 2], [1, 2, 3]]),
        normals=np.array([[0, 0, 1]] * 4),
    )
    assert not mesh._is_mapped
    mesh._map()
    assert mesh._is_mapped
    assert mesh._current_colors is None
    assert mesh._cached_colors is None
    mesh.update()
    assert len(mesh._overlays) == 0
    mesh.add_overlay(
        scalars=np.array([0, 1, 1, 0]),
        colormap=np.array([(255, 255, 255, 255), (0, 0, 0, 0)]),
        rng=[0, 1],
        opacity=None,
        name="test1",
    )
    assert_array_equal(
        mesh._current_colors, [[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]]
    )
    assert mesh._cached_colors is None
    assert len(mesh._overlays) == 1
    assert "test1" in mesh._overlays
    mesh.add_overlay(
        scalars=np.array([1, 1, 0, 0]),
        colormap=np.array([(255, 255, 255, 255), (0, 0, 0, 0)]),
        rng=[0, 1],
        opacity=None,
        name="test2",
    )
    assert_array_equal(
        mesh._current_colors, [[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]
    )
    assert mesh._cached_colors is not None
    assert len(mesh._overlays) == 2
    assert "test2" in mesh._overlays
    mesh.remove_overlay("test2")
    assert "test2" not in mesh._overlays
    mesh.update()
    assert len(mesh._overlays) == 1

    mesh.remove_overlay("test1")
    mesh.update()

    opacity = np.array([0.0, 0.5, 1.0, 0.25])
    mesh.add_overlay(
        scalars=np.array([0, 1, 1, 0]),
        colormap=np.array([(255, 255, 255, 255), (0, 0, 0, 255)]),
        rng=[0, 1],
        opacity=opacity,
        name="test3",
    )
    assert_allclose(mesh._current_colors[:, 3], opacity, atol=1.0 / 255.0)

    with pytest.raises(ValueError, match="one value per vertex"):
        mesh.add_overlay(
            scalars=np.array([0, 1, 1, 0]),
            colormap=np.array([(255, 255, 255, 255), (0, 0, 0, 255)]),
            rng=[0, 1],
            opacity=np.array([0.1, 0.2, 0.3]),
            name="bad-opacity",
        )

    # alpha compositing: transparent top keeps the bottom color, opaque top wins,
    # and a half-transparent white over opaque black is grey
    bottom = np.array([[0.0, 0, 0, 1]] * 3)
    top = np.array([[1.0, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 0.5]])
    assert_allclose(
        mesh._compute_over(bottom, top),
        [[0, 0, 0, 1], [1, 1, 1, 1], [0.5, 0.5, 0.5, 1]],
    )
    # a fully transparent result is black, and the inputs are left alone
    bottom, top = np.zeros((1, 4)), np.zeros((1, 4))
    assert_allclose(mesh._compute_over(bottom, top), [[0, 0, 0, 0]])
    assert_allclose(bottom, 0)
    assert_allclose(top, 0)

    mesh._clean()


@testing.requires_testing_data
def test_brain_gc(renderer_pyvistaqt, brain_gc):
    """Test that a minimal version of Brain gets GC'ed."""
    brain = Brain("fsaverage", "both", "inflated", subjects_dir=subjects_dir)
    brain.close()


@testing.requires_testing_data
def test_brain_data_gc(renderer_interactive_pyvistaqt, brain_gc):
    """Test that a version of Brain with added data gets GC'ed."""
    brain = _create_testing_brain(hemi="both", show_traces="vertex")
    brain.close()


def _reload_fail(name):
    raise RuntimeError(f"Should not load another 3D backend, got {name}")


@testing.requires_testing_data
def test_brain_offscreen(renderer_offscreen, brain_gc, monkeypatch):
    """Test what is specific to the offscreen backend: no window, no time viewer."""
    stc = read_source_estimate(fname_stc, subject=subject)
    kwargs = dict(subjects_dir=subjects_dir, hemi="lh", size=(300, 250))
    # asking for the time viewer fails before a Brain is created
    brains = set(Brain._instances)
    for bad in (dict(time_viewer=True), dict(show_traces=True)):
        with pytest.raises(RuntimeError, match="time viewer is not available"):
            stc.plot(**kwargs, **bad)
    assert set(Brain._instances) == brains
    brain = stc.plot(**kwargs)  # time_viewer="auto" resolves to no time viewer
    assert not brain.time_viewer
    with pytest.raises(RuntimeError, match="time viewer is not available"):
        brain.setup_time_viewer()
    brain.add_annotation("aparc")  # without the hover labels
    assert brain.screenshot().shape == (250, 300, 3)
    # closing the figure rather than the Brain cleans up the Brain too
    close_3d_figure(brain._renderer.figure)
    assert brain._cleaned
    # a report does not fall back to its default of pyvistaqt
    monkeypatch.setattr(renderer_offscreen, "_reload_backend", _reload_fail)
    Report().add_stc(stc, "stc", subjects_dir=subjects_dir, n_time_points=1)
    monkeypatch.undo()
    for gui, kwargs_gui in ((coregistration, {}), (dipolefit, dict(evoked=None))):
        with pytest.raises(RuntimeError, match="GUI is not available"):
            gui(**kwargs_gui)
    stc.subject = "fsaverage"  # wrong, but it has the patch files a flat map needs
    stc.plot(surface="flat", **kwargs).close()


@testing.requires_testing_data
def test_brain_routines(renderer_pyvistaqt, brain_gc):
    """Test backend agnostic Brain routines."""
    brain_klass = renderer_pyvistaqt.get_brain_class()
    from mne.viz._brain import Brain

    assert brain_klass == Brain


@testing.requires_testing_data
def test_brain_init(renderer_pyvistaqt, tmp_path, pixel_ratio, brain_gc):
    """Test initialization of the Brain instance."""

    class FakeSTC(_BaseSourceEstimate):
        def __init__(self):
            pass

    hemi = "lh"
    surf = "inflated"
    cortex = "low_contrast"
    title = "test"
    size = (300, 300)

    kwargs = dict(subject=subject, subjects_dir=subjects_dir)
    with pytest.raises(ValueError, match='"size" parameter must be'):
        Brain(hemi=hemi, surf=surf, size=[1, 2, 3], **kwargs)
    with pytest.raises(ValueError, match=".*hemi.*Allowed values.*"):
        Brain(hemi="foo", surf=surf, **kwargs)
    with pytest.raises(ValueError, match=".*view.*Allowed values.*"):
        Brain(hemi="lh", surf=surf, views="foo", **kwargs)
    with pytest.raises(TypeError, match="figure"):
        Brain(hemi=hemi, surf=surf, figure="foo", **kwargs)
    with pytest.raises(TypeError, match="interaction"):
        Brain(hemi=hemi, surf=surf, interaction=0, **kwargs)
    with pytest.raises(ValueError, match="interaction"):
        Brain(hemi=hemi, surf=surf, interaction="foo", **kwargs)
    with pytest.raises(FileNotFoundError, match=r"lh\.whatever"):
        Brain(hemi="lh", surf="whatever", **kwargs)
    with pytest.raises(ValueError, match="`surf` cannot be seghead"):
        Brain(hemi="lh", surf="seghead", **kwargs)
    with pytest.raises(ValueError, match="RGB argument"):
        Brain("sample", cortex="badcolor")
    # test no surfaces
    with pytest.raises(TypeError, match="missing 1 required positional"):
        Brain()
    renderer_pyvistaqt.backend._close_all()

    brain = Brain(
        hemi=hemi,
        surf=surf,
        size=size,
        title=title,
        cortex=cortex,
        units="m",
        silhouette=dict(decimate=0.95),
        **kwargs,
    )
    assert "data" not in brain._actors
    with pytest.raises(TypeError, match="not supported"):
        brain._check_stc(hemi="lh", array=FakeSTC(), vertices=None)
    with pytest.raises(ValueError, match="add_data"):
        brain.setup_time_viewer(time_viewer=True)
    brain._hemi = "foo"  # for testing: hemis
    with pytest.raises(ValueError, match="not be None"):
        brain._check_hemi(hemi=None)
    with pytest.raises(ValueError, match="Invalid.*hemi.*Allowed"):
        brain._check_hemi(hemi="foo")
    brain._hemi = hemi  # end testing: hemis
    with pytest.raises(ValueError, match="bool or positive"):
        brain._to_borders(None, None, "foo")
    assert brain.interaction == "trackball"
    # add_data
    stc = read_source_estimate(fname_stc)
    fmin = stc.data.min()
    fmax = stc.data.max()
    for h in brain._hemis:
        if h == "lh":
            hi = 0
        else:
            hi = 1
        hemi_data = stc.data[: len(stc.vertices[hi]), 10]
        hemi_vertices = stc.vertices[hi]

        with pytest.raises(TypeError, match="scale_factor"):
            brain.add_data(hemi_data, hemi=h, scale_factor="foo")
        with pytest.raises(TypeError, match="vector_alpha"):
            brain.add_data(hemi_data, hemi=h, vector_alpha="foo")
        with pytest.raises(ValueError, match="thresh"):
            brain.add_data(hemi_data, hemi=h, thresh=-1)
        with pytest.raises(ValueError, match="remove_existing"):
            brain.add_data(hemi_data, hemi=h, remove_existing=-1)
        with pytest.raises(ValueError, match="time_label_size"):
            brain.add_data(
                hemi_data, hemi=h, time_label_size=-1, vertices=hemi_vertices
            )
        with pytest.raises(ValueError, match="is positive"):
            brain.add_data(
                hemi_data, hemi=h, smoothing_steps=-1, vertices=hemi_vertices
            )
        with pytest.raises(TypeError, match="int or NoneType"):
            brain.add_data(hemi_data, hemi=h, smoothing_steps="foo")
        with pytest.raises(ValueError, match="dimension mismatch"):
            brain.add_data(array=np.array([0, 1, 2]), hemi=h, vertices=hemi_vertices)
        with pytest.raises(ValueError, match="vertices parameter must not be"):
            brain.add_data(hemi_data, fmin=fmin, hemi=hemi, fmax=fmax, vertices=None)
        with pytest.raises(ValueError, match="has shape"):
            brain.add_data(
                hemi_data[:, np.newaxis],
                fmin=fmin,
                hemi=hemi,
                fmax=fmax,
                vertices=None,
                time=[0, 1],
            )

        brain.add_data(
            hemi_data,
            fmin=fmin,
            hemi=h,
            fmax=fmax,
            colormap="hot",
            vertices=hemi_vertices,
            smoothing_steps="nearest",
            colorbar=(0, 0),
            time=None,
        )
        with pytest.raises(ValueError, match="brain has no defined times"):
            brain.set_time(0.0)
        assert brain.data["lh"]["array"] is hemi_data
        assert brain.views == ["lateral"]
        assert brain.hemis == ("lh",)
        brain.add_data(
            hemi_data[:, np.newaxis],
            fmin=fmin,
            hemi=h,
            fmax=fmax,
            colormap="hot",
            vertices=hemi_vertices,
            smoothing_steps=1,
            initial_time=0.0,
            colorbar=False,
            time=[0],
        )
        with pytest.raises(ValueError, match="the range of available times"):
            brain.set_time(7.0)
        brain.set_time(0.0)
        brain.set_time_point(0)  # should hit _safe_interp1d

        with pytest.raises(ValueError, match="consistent with"):
            brain.add_data(
                hemi_data[:, np.newaxis],
                fmin=fmin,
                hemi=h,
                fmax=fmax,
                colormap="hot",
                vertices=hemi_vertices,
                smoothing_steps="nearest",
                colorbar=False,
                time=[1],
            )
        with pytest.raises(ValueError, match="different from"):
            brain.add_data(
                hemi_data[:, np.newaxis][:, [0, 0]],
                fmin=fmin,
                hemi=h,
                fmax=fmax,
                colormap="hot",
                vertices=hemi_vertices,
            )
        with pytest.raises(ValueError, match="need shape"):
            brain.add_data(
                hemi_data[:, np.newaxis],
                time=[0, 1],
                fmin=fmin,
                hemi=h,
                fmax=fmax,
                colormap="hot",
                vertices=hemi_vertices,
            )
        with pytest.raises(ValueError, match="If array has 3"):
            brain.add_data(
                hemi_data[:, np.newaxis, np.newaxis],
                fmin=fmin,
                hemi=h,
                fmax=fmax,
                colormap="hot",
                vertices=hemi_vertices,
            )
    assert len(brain._actors["data"]) == 4
    assert not brain._scalar_bar.GetTitle()
    assert brain._scalar_bar.GetLabelFormat() == _auto_scalar_bar_fmt([fmin, fmax])
    # exercise the public LayeredMesh API via Brain.layered_meshes
    assert "lh" in brain.layered_meshes
    lm = brain.layered_meshes["lh"]
    assert isinstance(lm, LayeredMesh)
    lm.update_overlay(name="data", rng=[fmin, fmax])
    lm.update()
    with pytest.raises(ValueError, match="must have shape"):
        lm.update_overlay(name="data", scalars=np.ones(1))
    # remove_existing=False keeps the old overlay and adds a new one alongside
    assert list(brain._all_data.keys()) == ["data"]
    assert "data" in lm._overlays
    brain.add_data(
        hemi_data,
        fmin=fmin,
        hemi="lh",
        fmax=fmax,
        colormap="Blues",
        vertices=hemi_vertices,
        smoothing_steps="nearest",
        colorbar=False,
        key="overlay2",
        remove_existing=False,
    )
    assert "data" in brain._all_data and "overlay2" in brain._all_data
    assert "data" in lm._overlays and "overlay2" in lm._overlays
    assert brain._active_data_key == "overlay2"
    assert brain._all_data["overlay2"].colorbar_fmt is None
    brain.add_data(
        hemi_data,
        fmin=fmin,
        hemi="lh",
        fmax=fmax,
        colormap="Blues",
        vertices=hemi_vertices,
        smoothing_steps="nearest",
        colorbar=False,
        key="overlay3",
        remove_existing=False,
        colorbar_kwargs=dict(fmt="%.1f"),
    )
    assert brain._all_data["overlay3"].colorbar_fmt == "%.1f"
    brain.remove_data()
    assert "data" not in brain._actors
    assert brain._on_time_change not in ui_events._get_event_channel(brain).get(
        "time_change", {}
    )

    # add label
    label = read_label(fname_label)
    with pytest.raises(ValueError, match="not a filename"):
        brain.add_label(0)
    with pytest.raises(ValueError, match="does not exist"):
        brain.add_label("foo", subdir="bar")
    label.name = None  # test unnamed label
    brain.add_label(label, scalar_thresh=0.0, color="green")
    assert isinstance(brain.labels[label.hemi], list)
    overlays = brain.layered_meshes[label.hemi]._overlays
    assert "unnamed0" in overlays
    assert np.allclose(
        overlays["unnamed0"]._colormap[0], [0, 0, 0, 0]
    )  # first component is transparent
    assert np.allclose(
        overlays["unnamed0"]._colormap[1], [0, 128, 0, 255]
    )  # second is green
    brain.remove_labels()
    assert "unnamed0" not in overlays
    brain.add_label(str(fname_label))
    brain.add_label("V1", borders=True)
    brain.remove_labels()
    brain.remove_labels()

    # add foci
    brain.add_foci([0], coords_as_verts=True, hemi=hemi, color="blue")

    # add head and skull
    brain.add_head(color="red", alpha=0.1)
    brain.remove_head()
    brain.add_skull(outer=True, color="green", alpha=0.1)
    brain.remove_skull()

    # add volume labels
    plotargs = {
        "bcolor": (0.5, 0.5, 0.5),
        "border": False,
        "size": (0.2, 0.6),
        "loc": "upper left",
    }
    brain.add_volume_labels(
        aseg="aseg",
        labels=("Brain-Stem", "Left-Hippocampus", "Left-Amygdala"),
        legend=plotargs,
    )
    brain.remove_volume_labels()

    # add sensors
    info = read_info(fname_raw_testing)
    brain.add_sensors(info, trans=fname_trans)
    for kind in ("meg", "eeg", "fnirs", "ecog", "seeg", "dbs", "helmet"):
        brain.remove_sensors(kind)
    brain.add_sensors(info, trans=fname_trans)
    brain.remove_sensors()

    info["chs"][0]["coord_frame"] = 99
    with pytest.raises(RuntimeError, match='must be "meg", "head" or "mri"'):
        brain.add_sensors(info, trans=fname_trans)
    brain.close()

    # test sEEG projection onto inflated
    # make temp path to fake pial surface
    os.makedirs(tmp_path / subject / "surf", exist_ok=True)
    for hemi in ("lh", "rh"):
        # fake white surface for pial, and no .curv file
        copyfile(
            subjects_dir / subject / "surf" / f"{hemi}.white",
            tmp_path / subject / "surf" / f"{hemi}.pial",
        )
        copyfile(
            subjects_dir / subject / "surf" / f"{hemi}.inflated",
            tmp_path / subject / "surf" / f"{hemi}.inflated",
        )
    brain = Brain(
        hemi=hemi,
        surf=surf,
        size=size,
        title=title,
        cortex=cortex,
        units="m",
        subject=subject,
        subjects_dir=tmp_path,
    )
    proj_info = create_info([f"Ch{i}" for i in range(1, 7)], 1000, "seeg")
    pos = (
        np.array(
            [
                [25.85, 9.04, -5.38],
                [33.56, 9.04, -5.63],
                [40.44, 9.04, -5.06],
                [46.75, 9.04, -6.78],
                [-30.08, 9.04, 28.23],
                [-32.95, 9.04, 37.99],
                [-36.39, 9.04, 46.03],
            ]
        )
        / 1000
    )
    proj_info.set_montage(
        make_dig_montage(ch_pos=dict(zip(proj_info.ch_names, pos)), coord_frame="head")
    )
    brain.add_sensors(proj_info, trans=fname_trans)
    brain._subjects_dir = subjects_dir  # put back

    # add dipole
    dip = Dipole(
        times=[0],
        pos=[[-0.06439933, 0.00733009, 0.06280205]],
        amplitude=[3e-8],
        ori=[[0, 1, 0]],
        gof=50,
    )
    brain.add_dipole(
        dip, fname_trans, colors="blue", scales=5, alpha=0.5, mode="sphere"
    )
    brain.remove_dipole()

    with pytest.raises(ValueError, match="The number of colors"):
        brain.add_dipole(dip, fname_trans, colors=["red", "blue"])

    with pytest.raises(ValueError, match="The number of scales"):
        brain.add_dipole(dip, fname_trans, scales=[1, 2])

    fwd = read_forward_solution(fname_fwd)
    brain.add_forward(fwd, fname_trans, alpha=0.5, scale=10)
    brain.remove_forward()

    # fake incorrect coordinate frame
    fwd["coord_frame"] = 99
    with pytest.raises(RuntimeError, match='must be "head" or "mri"'):
        brain.add_forward(fwd, fname_trans)
    fwd["coord_frame"] = 2003
    with pytest.raises(RuntimeError, match='must be "head" or "mri"'):
        brain.add_forward(fwd, fname_trans)

    # add text
    brain.add_text(x=0, y=0, text="foo")
    with pytest.raises(ValueError, match="already exists"):
        brain.add_text(x=0, y=0, text="foo")
    brain.remove_text("foo")
    brain.add_text(x=0, y=0, text="foo")
    brain.remove_text()

    brain.close()


@testing.requires_testing_data
def test_surface_controls(renderer_interactive_pyvistaqt, brain_gc):
    """Test live cortex alpha/colormap, surf switching, and silhouette line width."""
    brain = _create_testing_brain(hemi="lh", show_traces=0.5, initial_time=0)

    brain.set_cortex_alpha(0.5)
    assert brain._alpha == 0.5

    mesh = brain.layered_meshes["lh"]
    old_colors = mesh._current_colors.copy()
    brain.set_cortex_colormap("bone")
    assert brain._cortex_preset == "bone"
    assert not np.allclose(mesh._current_colors, old_colors)

    old_coords = brain.geo["lh"].coords.copy()
    sphere = next(iter(brain._picked_points.values()))[0]
    vertex_id = sphere["vertex_id"]
    old_center = np.array(sphere["mesh"].center)

    brain.add_foci([vertex_id], coords_as_verts=True, hemi="lh")
    foci = brain._foci_data["lh"]["on_surface"][0]["glyph"]
    brain.show_view(azimuth=30, elevation=60)  # the morph keeps the user's view
    view = brain._renderer.get_camera()[2:4]
    # what the mouse rotates about, relative to the center of the brain
    focal_point = brain.plotter.camera.focal_point
    focal_point -= (old_coords.min(axis=0) + old_coords.max(axis=0)) / 2
    brain.set_surf("white")
    assert_allclose(brain._renderer.get_camera()[2:4], view, atol=1e-6)
    coords = brain.geo["lh"].coords
    center = (coords.min(axis=0) + coords.max(axis=0)) / 2
    assert_allclose(brain.plotter.camera.focal_point - center, focal_point, atol=1e-4)
    assert brain._surf == "white"
    assert not np.allclose(brain.geo["lh"].coords, old_coords)
    assert brain.layered_meshes["lh"]._vertices is brain.geo["lh"].coords
    new_center = np.array(sphere["mesh"].center)
    assert not np.allclose(new_center, old_center)
    assert_allclose(new_center, brain.geo["lh"].coords[vertex_id])
    assert_allclose(foci.center, brain.geo["lh"].coords[vertex_id], atol=1e-4)

    brain.set_surf("white")  # no-op, same surf
    assert brain._surf == "white"

    white = brain.geo["lh"].coords
    brain.widgets["unfold"].set_value(1.0)
    assert brain.widgets["surf"].get_value() == brain._surf == "inflated"
    inflated = brain.geo["lh"].coords
    brain.set_unfold(0.5)
    assert_allclose(brain.geo["lh"].coords, (white + inflated) / 2)
    assert brain.widgets["unfold"].get_value() == 0.5
    assert brain.widgets["surf"].get_value() == brain._surf == "white"
    with pytest.raises(ValueError, match="between 0 and 2"):
        brain.set_unfold(3)
    with pytest.raises(FileNotFoundError, match="no flatmap surface file"):
        brain.set_unfold(1.5)  # "sample" has no flat patch to unfold to

    assert not brain.silhouette
    brain.set_silhouette_line_width(3.0)
    assert brain.silhouette
    actors = brain._silhouette_actors
    assert len(actors) > 0
    assert all(a.GetVisibility() for a in actors)

    brain.set_silhouette_line_width(0.0)
    assert not brain.silhouette
    assert all(not a.GetVisibility() for a in actors)

    brain.set_silhouette_line_width(5.0)
    assert brain._silhouette_actors is actors
    assert all(a.GetVisibility() for a in actors)

    brain.close()


@testing.requires_testing_data
def test_brain_flat(renderer_interactive_pyvistaqt, brain_gc):
    """Test flat surfaces: switching to and from them, and the 2D-only GUI."""
    # "sample" has no patch files, but fsaverage ships the ones a flat map needs
    kwargs = dict(hemi="lh", subjects_dir=subjects_dir, size=300)
    with pytest.raises(ValueError, match='silhouette is not supported for surf="flat"'):
        Brain("fsaverage", surf="flat", silhouette=True, **kwargs)

    # start from a 3D surface: switching *to* flat is what has to reframe the
    # camera and retriangulate, so the checks below have to run after a switch
    brain = Brain("fsaverage", surf="white", unfold=1, **kwargs)  # i.e., inflated
    n_vertices = len(brain.geo["lh"].coords)
    brain.add_data(
        np.zeros((n_vertices, 3)),
        vertices=np.arange(n_vertices),
        hemi="lh",
        colormap="hot",
        fmin=0,
        fmax=1,
        time=[0, 1, 2],
        smoothing_steps=1,
    )
    brain.setup_time_viewer(show_traces="label")
    mesh = brain.layered_meshes["lh"]
    n_faces_3d = mesh._polydata.n_cells
    coords_3d = brain.geo["lh"].coords.copy()

    brain.set_unfold(1.5)
    assert mesh._polydata.n_cells < n_faces_3d
    assert brain._surf == "inflated" and brain.interaction == "trackball"

    # a flat patch drops the triangles outside it, but keeps every vertex, so
    # the overlays stay valid
    brain.set_surf("flat")
    assert brain._surf == "flat"
    assert mesh._polydata.n_points == n_vertices
    assert mesh._polydata.n_cells < n_faces_3d
    assert_allclose(np.ptp(brain.geo["lh"].coords[:, 2]), 0, atol=1e-6)  # planar
    assert mesh._vertices is brain.geo["lh"].coords
    assert brain.views == ["flat"]
    n_faces_flat = mesh._polydata.n_cells

    # NB the camera reframing that switching to flat does (see
    # Brain._fit_flat_camera) is deliberately not asserted here: the offscreen
    # camera never leaves its default state under this fixture, so any check of
    # it passes whether or not the reframing happened

    # a flat map is 2D, so it gets the rubber-band style rather than a 3D one
    assert brain.interaction == "rubber_band_2d"
    with pytest.warns(RuntimeWarning, match='ignored for surf="flat"'):
        brain.interaction = "trackball"
    assert brain.interaction == "rubber_band_2d"

    # every views dict holds all the 3D view names, so a flat map could
    # otherwise be rotated edge-on
    camera = brain._renderer.get_camera()
    with pytest.warns(RuntimeWarning, match='view="lateral" is ignored'):
        brain.show_view("lateral")
    assert_allclose(brain._renderer.get_camera()[2], camera[2], atol=1e-6)  # azimuth
    brain.show_view("flat")  # the one valid view still works
    brain.reset_view()

    # controls that cannot act on a flat patch are greyed out, not dropped,
    # because the surface can be switched back and forth live
    assert not brain.widgets["orientation"].is_enabled()
    assert not brain.widgets["silhouette"].is_enabled()
    keys = brain.plotter.iren._key_press_event_callbacks
    assert "Left" not in keys  # a flat map cannot be rotated
    with pytest.raises(ValueError, match='silhouette is not supported for surf="flat"'):
        brain.set_silhouette_line_width(3.0)

    # picking a parcel must not compute adjacency from the patch-restricted
    # triangles, which are only a subset of the full surface
    ui_events.publish(brain, ui_events.VertexSelect(hemi="lh", vertex_id=10000))
    assert len(brain._picked_patches["lh"]) == 1
    ui_events.publish(brain, ui_events.VertexSelect(hemi="lh", vertex_id=10000))
    assert len(brain._picked_patches["lh"]) == 0

    # switching back to 3D restores the triangulation, geometry and controls
    brain.set_surf("inflated")
    assert mesh._polydata.n_cells == n_faces_3d
    assert mesh._polydata.n_cells > n_faces_flat
    assert_allclose(brain.geo["lh"].coords, coords_3d, atol=0)
    assert np.ptp(coords_3d[:, 2]) > 1  # was not planar to begin with
    assert brain.views == ["lateral"]
    assert brain.interaction == "trackball"
    assert brain.widgets["orientation"].is_enabled()
    assert brain.widgets["silhouette"].is_enabled()
    assert "Left" in keys
    brain.show_view("medial")  # no longer ignored

    brain.close()


def test_add_annotation(renderer_interactive_pyvistaqt, brain_gc, qtbot):
    """Test add_annotation."""
    annots = [
        "aparc",
        subjects_dir / "fsaverage" / "label" / "lh.PALS_B12_Lobes.annot",
        [read_label(fname_label, "fsaverage"), read_label(fname_label2, "fsaverage")],
    ]
    borders = [True, 1, 2]
    alphas = [1, 0.5, 0]
    colors = [None, "r", "b"]
    size = (100, 100)
    brain = Brain(
        subject="fsaverage",
        hemi="both",
        size=size,
        surf="inflated",
        subjects_dir=subjects_dir,
    )
    with pytest.raises(FileNotFoundError, match="does not exist"):
        brain.add_annotation("foo")
    brain.add_annotation(annots[1])
    brain.close()

    brain = Brain(
        subject="fsaverage",
        hemi="lh",
        size=(300, 300),
        surf="inflated",
        subjects_dir=subjects_dir,
    )
    for a, b, p, color in zip(annots, borders, alphas, colors):
        brain.add_annotation(a, b, p, color=color)

    # hover the annotation through the real event chain (Qt mouse move ->
    # VTK MouseMoveEvent -> observer -> vtkCellPicker -> caption); the hover
    # observer reads the most recently added annotation, so add it last
    brain.add_annotation(annots[1], hover=True)
    from qtpy.QtCore import QPoint

    # MNE_3D_BACKEND_TESTING hides all actors, but VTK only picks visible ones
    for mesh in brain.layered_meshes.values():
        mesh._actor.SetVisibility(True)
    brain.show_view("lateral")
    with qtbot.waitExposed(brain.plotter.app_window):
        brain.show()
    widget = brain.plotter.interactor
    # hover the vertex closest to the camera (cannot be occluded)
    _, point = _closest_vertex_point(brain, widget)
    caption = brain._annots["lh"][-1]["caption"]
    assert not caption.GetVisibility()
    with catch_logging(verbose="debug") as log:
        _send_mouse_move(widget, point)
    assert "Hovering label" in log.getvalue()
    assert caption.GetVisibility()
    names = {label.name for label in brain._annots["lh"][-1]["labels"]}
    assert caption.GetCaption() in names
    with catch_logging(verbose="debug") as log:
        _send_mouse_move(widget, point)
    assert "Same label hovered" in log.getvalue()
    with catch_logging(verbose="debug") as log:
        _send_mouse_move(widget, QPoint(1, 1))  # background corner
    assert "No mesh picked, hiding" in log.getvalue()
    assert not caption.GetVisibility()
    brain.close()


@testing.requires_testing_data
def test_scalar_bar_ticks_title_and_hover(
    renderer_interactive_pyvistaqt, brain_gc, qtbot
):
    """Test scalar bar tick marks, title truncation, and hover info toggle."""
    long_title = "a" * 40
    brain = _create_testing_brain(
        hemi="lh",
        show_traces=False,
        add_data_kwargs=dict(colorbar_kwargs=dict(title=long_title)),
    )
    n_labels = brain._scalar_bar.GetNumberOfLabels()
    ticks = brain._scalar_bar_ticks
    assert ticks.GetNumberOfLabels() == n_labels
    assert ticks.GetTickVisibility()
    assert not ticks.GetLabelVisibility()
    title = brain._scalar_bar.GetTitle()
    assert title.endswith("…")
    assert len(title) <= 20

    assert brain._show_hover_info is False
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest

    # MNE_3D_BACKEND_TESTING hides all actors, but VTK only picks visible ones
    for mesh in brain.layered_meshes.values():
        mesh._actor.SetVisibility(True)
    brain.show_view("lateral")
    with qtbot.waitExposed(brain.plotter.app_window):
        brain.show()
    widget = brain.plotter.interactor
    vertex_id, point = _closest_vertex_point(brain, widget)
    _send_mouse_move(widget, point)
    assert not brain._hover_caption.GetVisibility()  # toggle is off

    QTest.keyClick(widget, Qt.Key_V)  # the hover-info toggle shortcut
    assert brain._show_hover_info is True
    _send_mouse_move(widget, point)
    assert brain._hover_caption.GetVisibility()
    assert "vertex" in brain._hover_caption.GetCaption()
    _send_mouse_move(widget, QPoint(1, 1))  # background corner hides it
    assert not brain._hover_caption.GetVisibility()

    QTest.keyClick(widget, Qt.Key_V)
    assert brain._show_hover_info is False
    assert not brain._hover_caption.GetVisibility()
    brain.close()


@testing.requires_testing_data
def test_add_sensors_scales(renderer_interactive_pyvistaqt):
    """Test sensor_scales parameter."""
    kwargs = dict(subject=subject, subjects_dir=subjects_dir)
    hemi = "lh"
    surf = "white"
    cortex = "low_contrast"
    title = "test"
    size = (300, 300)

    brain = Brain(
        hemi=hemi,
        surf=surf,
        size=size,
        title=title,
        cortex=cortex,
        units="m",
        silhouette=dict(decimate="oct6"),
        **kwargs,
    )

    proj_info = create_info([f"Ch{i}" for i in range(1, 7)], 1000, "seeg")
    pos = (
        np.array(
            [
                [25.85, 9.04, -5.38],
                [33.56, 9.04, -5.63],
                [40.44, 9.04, -5.06],
                [46.75, 9.04, -6.78],
                [-30.08, 9.04, 28.23],
                [-32.95, 9.04, 37.99],
            ]
        )
        / 1000
    )
    proj_info.set_montage(
        make_dig_montage(ch_pos=dict(zip(proj_info.ch_names, pos)), coord_frame="head")
    )

    for sensor_colors, sensor_scales, expectation in [
        (
            {"seeg": ["k"] * 5},
            {"seeg": [2] * 6},
            pytest.raises(
                ValueError,
                match=r"Invalid value for the 'len\(sensor_colors\['seeg'\]\)' "
                r"parameter. Allowed values are \d+ and \d+, but got \d+ instead",
            ),
        ),
        (
            {"seeg": ["k"] * 6},
            {"seeg": [2] * 5},
            pytest.raises(
                ValueError,
                match=r"Invalid value for the 'len\(sensor_scales\['seeg'\]\)' "
                r"parameter. Allowed values are \d+ and \d+, but got \d+ instead",
            ),
        ),
        (
            "NotAColor",
            2,
            pytest.raises(
                ValueError,
                match=r".* is not a valid color value",
            ),
        ),
        (
            "k",
            "k",
            pytest.raises(
                AssertionError,
                match=r"scales for .* must contain only numerical values, got .* "
                r"instead.",
            ),
        ),
        (
            "k",
            2,
            nullcontext(),
        ),
        (
            ["k"] * 6,
            [2] * 6,
            nullcontext(),
        ),
        (
            {"seeg": ["k"] * 6},
            {"seeg": [2] * 6},
            nullcontext(),
        ),
    ]:
        with expectation:
            brain.add_sensors(
                proj_info,
                trans=fname_trans,
                sensor_colors=sensor_colors,
                sensor_scales=sensor_scales,
            )
    brain.close()


def _assert_view_allclose(
    brain,
    roll,
    distance,
    azimuth,
    elevation,
    focalpoint,
    align=True,
):
    __tracebackhide__ = True
    r_, d_, a_, e_, f_ = brain.get_view(align=align)
    assert_allclose(r_, roll, err_msg="Roll")
    assert_allclose(d_, distance, rtol=1e-5, err_msg="Distance")
    assert_allclose(a_, azimuth, rtol=1e-5, atol=1e-6, err_msg="Azimuth")
    assert_allclose(e_, elevation, rtol=1e-5, atol=1e-6, err_msg="Elevation")
    assert_allclose(f_, focalpoint, err_msg="Focal point")
    cam = brain._renderer.figure.plotter.camera
    assert_allclose(cam.GetFocalPoint(), focalpoint, err_msg="Camera focal point")
    assert_allclose(cam.GetDistance(), distance, rtol=1e-5, err_msg="Camera distance")
    assert_allclose(cam.GetRoll(), roll, atol=1e-5, err_msg="Camera roll")


@pytest.mark.parametrize("align", (True, False))
def test_view_round_trip(renderer_interactive_pyvistaqt, tmp_path, brain_gc, align):
    """Test get_view / set_view round-trip."""
    brain = _create_testing_brain(hemi="lh")
    img = brain.screenshot()
    roll, distance, azimuth, elevation, focalpoint = brain.get_view(align=align)
    brain.show_view(
        azimuth=azimuth,
        elevation=elevation,
        focalpoint=focalpoint,
        roll=roll,
        distance=distance,
        align=align,
    )
    img_1 = brain.screenshot()
    assert_allclose(img, img_1)
    _assert_view_allclose(brain, roll, distance, azimuth, elevation, focalpoint, align)

    # Now with custom values
    roll, distance, focalpoint = 1, 500, (1e-5, 1e-5, 1e-5)
    view_args = dict(roll=roll, distance=distance, focalpoint=focalpoint, align=align)
    brain.show_view(**view_args)
    _assert_view_allclose(brain, roll, distance, azimuth, elevation, focalpoint, align)

    # test get_view
    azimuth, elevation = 180.0, 90.0
    view_args.update(azimuth=azimuth, elevation=elevation)
    brain.show_view(**view_args)
    _assert_view_allclose(brain, roll, distance, azimuth, elevation, focalpoint, align)
    brain.close()


def test_image_screenshot(
    renderer_interactive_pyvistaqt,
    tmp_path,
    pixel_ratio,
    brain_gc,
):
    """Test screenshot and image saving."""
    size = (300, 300)
    brain = _create_testing_brain(hemi="rh", show_traces=False, size=size)
    for mesh in brain.layered_meshes.values():
        mesh._actor.SetVisibility(True)
    azimuth, elevation = 360.0, 90.0
    fname = tmp_path / "test.png"
    assert not fname.is_file()
    brain.save_image(fname)
    assert fname.is_file()
    fp = np.array(brain._renderer.figure.plotter.renderer.ComputeVisiblePropBounds())
    fp = (fp[1::2] + fp[::2]) * 0.5
    for view_args in (
        dict(azimuth=azimuth, elevation=elevation, focalpoint="auto"),
        dict(view="lateral", hemi="rh"),
    ):
        brain.show_view(**view_args)
        _, _, a_, e_, f_ = brain.get_view()
        assert_allclose(a_, azimuth, atol=1e-6)
        assert_allclose(e_, elevation)
        assert_allclose(f_, fp, atol=1e-6)
    img = brain.screenshot(mode="rgba")
    want_size = np.array([size[0] * pixel_ratio, size[1] * pixel_ratio, 4])
    # on macOS sometimes matplotlib is HiDPI and VTK is not...
    div = 2 if np.allclose(img.shape[:2], want_size[:2] / 2.0, atol=15) else 1
    want_size[:2] /= div
    assert_allclose(img.shape, want_size, atol=15)

    # Test whether the renderer has properly updated before the screenshot was taken.
    brain.set_time(1)
    img1 = brain.screenshot(mode="rgba")
    brain.set_time(2)
    img2 = brain.screenshot(mode="rgba")
    brain.set_time(1)
    img3 = brain.screenshot(mode="rgba")
    assert not np.array_equal(img1, img2)
    assert_array_equal(img1, img3)

    # Test scaled screenshot and save_image (issue #14385)
    img_scaled = brain.screenshot(mode="rgba", scale=2)
    assert_allclose(img_scaled.shape[:2], [s * 2 for s in img1.shape[:2]])
    from PIL import Image

    img_downscaled = np.array(
        Image.fromarray(img_scaled).resize(
            (img1.shape[1], img1.shape[0]), resample=Image.Resampling.BILINEAR
        )
    )
    corr = np.corrcoef(img1[..., :3].ravel(), img_downscaled[..., :3].ravel())[0, 1]
    assert corr > 0.95

    fname_scaled = tmp_path / "test_scaled.png"
    brain.save_image(fname_scaled, scale=2)
    assert fname_scaled.is_file()

    with pytest.raises(TypeError, match="scale must be an int"):
        brain.screenshot(scale=1.5)

    brain.close()


@testing.requires_testing_data
@pytest.mark.skipif(
    os.getenv("CI_OS_NAME", "").startswith("macos"),
    reason="Unreliable/segfault on macOS CI",
)
@pytest.mark.parametrize("hemi", ("lh", "rh"))
def test_single_hemi(hemi, renderer_interactive_pyvistaqt, brain_gc):
    """Test single hemi support."""
    stc = read_source_estimate(fname_stc)
    idx, order = (0, 1) if hemi == "lh" else (1, -1)
    stc = SourceEstimate(
        getattr(stc, f"{hemi}_data"), [stc.vertices[idx], []][::order], 0, 1, "sample"
    )
    brain = stc.plot(
        subjects_dir=subjects_dir, hemi="both", size=300, cortex="0.5"
    )  # single cortex string arg
    brain.close()

    # test skipping when len(vertices) == 0
    stc.vertices[1 - idx] = np.array([])
    brain = stc.plot(subjects_dir=subjects_dir, hemi=hemi, size=300)
    brain.close()


@testing.requires_testing_data
@pytest.mark.slowtest
@pytest.mark.parametrize("interactive_state", (False, True))
def test_brain_save_movie(tmp_path, renderer_pyvistaqt, brain_gc, interactive_state):
    """Test saving a movie of a Brain instance."""
    pytest.importorskip("imageio")
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")

    brain = _create_testing_brain(
        hemi="lh", time_viewer=False, cortex=["r", "b"]
    )  # custom binarized
    filename = tmp_path / "brain_test.mov"

    try:
        # for coverage, we set interactivity
        if interactive_state:
            brain._renderer.plotter.enable()
        else:
            brain._renderer.plotter.disable()
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            brain.save_movie(
                filename, time_dilation=1, tmin=1, tmax=1.1, bad_name="blah"
            )
        assert not filename.is_file()
        tmin = 1
        tmax = 5
        duration = np.floor(tmax - tmin)
        brain.save_movie(
            filename, time_dilation=1.0, tmin=tmin, tmax=tmax, interpolation="nearest"
        )
        assert filename.is_file()
        _, nsecs = imageio_ffmpeg.count_frames_and_secs(filename)
        assert_allclose(duration, nsecs, atol=0.2)

        os.remove(filename)
    finally:
        brain.close()


_TINY_SIZE = (350, 300)


def tiny(tmp_path):
    """Create a tiny fake brain."""
    # This is a minimal version of what we need for our viz-with-timeviewer
    # support currently
    subject = "test"
    (tmp_path / subject).mkdir()
    subject_dir = tmp_path / subject
    (subject_dir / "surf").mkdir()
    surf_dir = subject_dir / "surf"
    rng = np.random.default_rng(0)
    rr = rng.standard_normal((4, 3))
    tris = np.array([[0, 1, 2], [2, 1, 3]])
    curv = rng.standard_normal(len(rr))
    with open(surf_dir / "lh.curv", "wb") as fid:
        fid.write(np.array([255, 255, 255], dtype=np.uint8))
        fid.write(np.array([len(rr), 0, 1], dtype=">i4"))
        fid.write(curv.astype(">f4"))
    write_surface(surf_dir / "lh.white", rr, tris)
    write_surface(surf_dir / "rh.white", rr, tris)  # needed for vertex tc
    vertices = [np.arange(len(rr)), []]
    data = rng.standard_normal((len(rr), 10))
    stc = SourceEstimate(data, vertices, 0, 1, subject)
    brain = stc.plot(subjects_dir=tmp_path, hemi="lh", surface="white", size=_TINY_SIZE)
    # in principle this should be sufficient:
    #
    # ratio = brain.mpl_canvas.canvas.window().devicePixelRatio()
    #
    # but in practice VTK can mess up sizes, so let's just calculate it.
    sz = brain.plotter.size()
    sz = (sz.width(), sz.height())
    sz_ren = brain.plotter.renderer.GetSize()
    ratio = np.round(np.median(np.array(sz_ren) / np.array(sz))).astype(int)
    return brain, ratio


@pytest.mark.filterwarnings("ignore:.*constrained_layout not applied.*:")
def test_brain_screenshot(renderer_interactive_pyvistaqt, tmp_path, brain_gc):
    """Test time viewer screenshot."""
    # This is broken on Conda + GHA for some reason
    tiny_brain, ratio = tiny(tmp_path)
    img_nv = tiny_brain.screenshot(time_viewer=False)
    want = (_TINY_SIZE[1] * ratio, _TINY_SIZE[0] * ratio, 3)
    assert img_nv.shape == want
    img_v = tiny_brain.screenshot(time_viewer=True)
    assert img_v.shape[1:] == want[1:]
    assert_allclose(img_v.shape[0], want[0] * 4 / 3, atol=3)  # some slop
    tiny_brain.close()


def _assert_brain_range(brain, rng):
    __tracebackhide__ = True
    assert brain._cmap_range == rng, "brain._cmap_range == rng"
    for hemi, layerer in brain.layered_meshes.items():
        for key, mesh in layerer._overlays.items():
            if key == "curv":
                continue
            assert mesh._rng == rng, (
                f"layered_meshes[{repr(hemi)}][{repr(key)}]._rng != {rng}"
            )


@testing.requires_testing_data
@pytest.mark.slowtest
def test_brain_time_viewer(renderer_interactive_pyvistaqt, pixel_ratio, brain_gc):
    """Test time viewer primitives."""
    with pytest.raises(ValueError, match="between 0 and 1"):
        _create_testing_brain(hemi="lh", show_traces=-1.0)
    with pytest.raises(ValueError, match="got unknown keys"):
        _create_testing_brain(
            hemi="lh", surf="white", src="volume", volume_options={"foo": "bar"}
        )
    with pytest.raises(ValueError, match="Invalid value for"):
        _create_testing_brain(
            hemi="lh",
            surf="white",
            src="volume",
            volume_options={"interpolation": "bar"},
        )
    brain = _create_testing_brain(
        hemi="both",
        show_traces=False,
        brain_kwargs=dict(silhouette=dict(decimate="ico5")),
    )
    # test sub routines when show_traces=False
    brain._on_pick(None, None)
    brain._configure_vertex_time_course()
    brain._configure_label_time_course()
    brain.setup_time_viewer()  # for coverage
    brain.set_time(1)
    brain.set_time_point(0)
    brain.show_view("lat")
    brain.show_view("medial")
    brain.set_data_smoothing(1)
    _assert_brain_range(brain, [0.1, 0.3])
    # the dock follows limits that get bumped to keep fmin <= fmid <= fmax
    brain.update_lut(fmin=0.25)
    for key, val in dict(fmin=0.25, fmid=0.25, fmax=0.3).items():
        val *= brain._data.fscale
        assert brain.widgets[key].get_value() == pytest.approx(val)
        assert brain.widgets[f"entry_{key}"].get_value() == pytest.approx(val)
    from mne.utils import use_log_level

    with use_log_level("debug"):
        brain.update_lut(fmin=12.0)
    assert brain._data.fmin == 12.0
    brain.update_lut(fmax=4.0)
    _assert_brain_range(brain, [4.0, 4.0])
    brain.update_lut(fmid=6.0)
    _assert_brain_range(brain, [4.0, 6.0])
    brain.update_lut(fmid=4.0)
    brain._update_fscale(1.2**0.25)
    brain._update_fscale(1.2**-0.25)
    brain.update_lut(fmin=12.0, fmid=4.0)
    _assert_brain_range(brain, [4.0, 12.0])
    # one at a time no-op
    r_, d_, a_, e_, f_ = brain.get_view()
    _assert_view_allclose(brain, r_, d_, a_, e_, f_)
    brain.show_view(verbose="debug")  # should be a no-op
    _assert_view_allclose(brain, r_, d_, a_, e_, f_)
    brain._set_camera(verbose="debug")  # also no-op
    _assert_view_allclose(brain, r_, d_, a_, e_, f_)
    want_view = np.array([r_, d_, a_, e_], float)  # ignore focalpoint
    for k, v in (("roll", r_), ("distance", d_), ("azimuth", a_), ("elevation", e_)):
        brain.show_view(**{k: v})
        _assert_view_allclose(brain, r_, d_, a_, e_, f_)
    got_view = np.array(brain.get_view()[:4], float)
    assert_allclose(got_view, want_view, rtol=1e-5, atol=1e-6)
    brain._rotate_camera("azimuth", 15)
    want_view[2] += 15
    got_view = np.array(brain.get_view()[:4], float)
    # roll changes when you adjust these because of the affine
    assert_allclose(got_view[1:], want_view[1:], rtol=1e-5, atol=1e-6)
    brain._rotate_camera("elevation", 15)
    want_view[3] += 15
    got_view = np.array(brain.get_view()[:4], float)
    assert_allclose(got_view[1:], want_view[1:], rtol=1e-5, atol=1e-6)
    brain.toggle_interface()
    brain.toggle_interface(value=False)
    brain.set_playback_speed(0.1)
    brain.toggle_playback()
    brain.toggle_playback(value=False)
    brain.apply_auto_scaling()
    brain.restore_user_scaling()
    brain.reset()

    assert brain.help_canvas is not None
    assert not brain.help_canvas.isVisible()
    brain.help()
    assert brain.help_canvas.isVisible()
    brain.help_canvas.hide()
    assert not brain.help_canvas.isVisible()
    brain.status_msg.widget.mousePressEvent(None)
    assert brain.help_canvas.isVisible()

    # screenshot
    # Need to turn the interface back on otherwise the window is too wide
    # (it keeps the window size and expands the 3D area when the interface
    # is toggled off)
    brain.toggle_interface(value=True)
    brain.show_view(azimuth=180.0, elevation=90.0)
    img = brain.screenshot(mode="rgb")
    want_shape = np.array([300 * pixel_ratio, 300 * pixel_ratio, 3])
    assert_allclose(img.shape, want_shape, atol=30)
    brain.close()


@testing.requires_testing_data
def test_brain_overlay_selector(renderer_interactive_pyvistaqt, brain_gc):
    """Test the Overlay dropdown widget shown when multiple overlays are active."""
    brain = _create_testing_brain(hemi="lh", show_traces=False)

    # with a single overlay the selector widget should exist but be hidden
    assert "data_key" in brain.widgets
    assert not brain.widgets["data_key"].is_visible()
    assert brain._active_data_key == "data"

    # add a second overlay — widget should become visible and list both keys
    stc = read_source_estimate(fname_stc)
    hemi_data = stc.data[: len(stc.vertices[0]), 0]
    brain.add_data(
        hemi_data,
        fmin=stc.data.min(),
        fmax=stc.data.max(),
        hemi="lh",
        colormap="Blues",
        vertices=stc.vertices[0],
        smoothing_steps="nearest",
        colorbar=False,
        key="overlay2",
        remove_existing=False,
    )
    assert brain.widgets["data_key"].is_visible()
    assert brain.widgets["data_key"].get_value() == "overlay2"
    assert brain._active_data_key == "overlay2"

    # switching the dropdown updates the active key and refreshes sliders
    brain.widgets["data_key"].set_value("data")
    assert brain._active_data_key == "data"

    brain.widgets["data_key"].set_value("overlay2")
    assert brain._active_data_key == "overlay2"

    brain.close()


@testing.requires_testing_data
def test_brain_overlay_switch_label_mode(renderer_interactive_pyvistaqt, brain_gc):
    """Overlay switching in label-traces mode must not auto-pick labels.

    Regression: _update_peak_vertices published VertexSelect events in label
    mode, toggling the label containing each hemi's peak on every switch (and
    crashing outright for overlays added without an src).
    """
    brain = _create_testing_brain(hemi="lh", show_traces="label", initial_time=0)
    assert brain.traces_mode == "label"
    vertices = brain._all_data["data"].hemis["lh"].vertices
    time = brain._all_data["data"].time
    array2 = np.zeros((len(vertices), len(time)))
    array2[0] = 1.0
    brain.add_data(
        array2,
        fmin=0.0,
        fmid=0.5,
        fmax=1.0,
        vertices=vertices,
        time=time,
        hemi="lh",
        colormap="hot",
        key="data2",
        smoothing_steps=0,
        remove_existing=False,
    )
    assert brain._active_data_key == "data2"
    assert sum(len(v) for v in brain._picked_patches.values()) == 0
    brain.close()


@testing.requires_testing_data
@pytest.mark.parametrize(
    "hemi, src",
    [
        ("lh", "surface"),
        pytest.param("rh", "surface", marks=pytest.mark.slowtest),
        pytest.param("split", "surface", marks=pytest.mark.slowtest),
        pytest.param("both", "surface", marks=pytest.mark.slowtest),
        pytest.param("lh", "vector", marks=pytest.mark.slowtest),
        pytest.param("rh", "volume", marks=pytest.mark.slowtest),
        pytest.param("both", "mixed", marks=pytest.mark.slowtest),
    ],
)
def test_brain_traces_basic(renderer_interactive_pyvistaqt, hemi, src, brain_gc):
    """Test brain traces."""
    hemi_str = list()
    if src in ("surface", "vector", "mixed"):
        hemi_str.extend([hemi] if hemi in ("lh", "rh") else ["lh", "rh"])
    if src in ("mixed", "volume"):
        hemi_str.extend(["vol"])

    # label traces
    brain = _create_testing_brain(
        hemi=hemi,
        surf="white",
        src=src,
        show_traces="label",
        # for speed, don't upsample
        volume_options=dict(resolution=None, interpolation="nearest"),
        n_time=5,
        initial_time=0,
    )
    if src == "surface":
        brain._data.src = None  # test src=None
    if src in ("surface", "vector", "mixed"):
        assert brain.show_traces
        assert brain.traces_mode == "label"
        brain.widgets["extract_mode"].set_value("max")

        # test picking a cell at random
        rng = np.random.default_rng(0)
        for idx, current_hemi in enumerate(hemi_str):
            if current_hemi == "vol":
                continue
            current_mesh = brain.layered_meshes[current_hemi]._polydata
            cell_id = rng.integers(0, current_mesh.n_cells)
            test_picker = TstVTKPicker(current_mesh, cell_id, current_hemi, brain)
            assert len(brain._picked_patches[current_hemi]) == 0
            brain._on_pick(test_picker, None)
            assert len(brain._picked_patches[current_hemi]) == 1
            for label_id in list(brain._picked_patches[current_hemi]):
                label = brain._annotation_labels[current_hemi][label_id]
                assert isinstance(label._line, Line2D)
            brain.widgets["extract_mode"].set_value("mean")
            brain.clear_glyphs()
            assert len(brain._picked_patches[current_hemi]) == 0
            brain._on_pick(test_picker, None)  # picked and added
            assert len(brain._picked_patches[current_hemi]) == 1
            brain._on_pick(test_picker, None)  # picked again so removed
            assert len(brain._picked_patches[current_hemi]) == 0
        # test switching from 'label' to 'vertex'
        brain.widgets["annotation"].set_value("None")
        brain.widgets["extract_mode"].set_value("max")
    else:  # volume
        assert "annotation" not in brain.widgets
        assert "extract_mode" not in brain.widgets
    # closing a linked figure must not tear down this one's time viewer
    fig = Figure()
    ui_events.link(fig, brain)
    ui_events.publish(fig, ui_events.FigureClosing())
    assert brain.widgets and brain.mpl_canvas is not None
    brain.close()
    assert brain.widgets is None and brain.mpl_canvas is None


@testing.requires_testing_data
@pytest.mark.parametrize(
    "hemi, src",
    [
        ("lh", "surface"),
        pytest.param("rh", "surface", marks=pytest.mark.slowtest),
        pytest.param("split", "surface", marks=pytest.mark.slowtest),
        pytest.param("both", "surface", marks=pytest.mark.slowtest),
        pytest.param("lh", "vector", marks=pytest.mark.slowtest),
        pytest.param("rh", "volume", marks=pytest.mark.slowtest),
        pytest.param("both", "mixed", marks=pytest.mark.slowtest),
    ],
)
def test_brain_traces_vertex(
    renderer_interactive_pyvistaqt, hemi, src, tmp_path, brain_gc
):
    """Test brain traces vertex mode."""
    hemi_str = list()
    if src in ("surface", "vector", "mixed"):
        hemi_str.extend([hemi] if hemi in ("lh", "rh") else ["lh", "rh"])
    if src in ("mixed", "volume"):
        hemi_str.extend(["vol"])
    # vertex traces
    brain = _create_testing_brain(
        hemi=hemi,
        surf="white",
        src=src,
        show_traces=0.5,
        initial_time=0,
        volume_options=None,  # for speed, don't upsample
        n_time=1 if src == "mixed" else 5,
        add_data_kwargs=dict(colorbar_kwargs=dict(n_labels=3)),
    )
    assert brain.show_traces
    assert brain.traces_mode == "vertex"
    assert hasattr(brain, "_picked_points")
    assert brain._scalar_bar.GetNumberOfLabels() == 3

    # add foci should work for 'lh', 'rh' and 'vol'
    for current_hemi in hemi_str:
        brain.add_foci([[0, 0, 0]], hemi=current_hemi)
        assert_array_equal(brain._foci_data[current_hemi]["foci"], [[0, 0, 0]])

    # test points picked by default
    picked_points = brain.get_picked_points()
    spheres = sum(brain._picked_points.values(), list())
    for current_hemi in hemi_str:
        assert len(picked_points[current_hemi]) == 1
    n_spheres = len(hemi_str)
    n_actors = n_spheres
    if hemi == "split" and src in ("mixed", "volume"):
        n_spheres += 1
    assert len(spheres) == n_spheres

    # test that there are actually enough actors
    assert len(brain._actors["data"]) == n_actors

    # test switching from 'vertex' to 'label'
    if src == "surface":
        brain.widgets["annotation"].set_value("aparc")
        brain.widgets["annotation"].set_value("None")
    # test removing points
    brain.clear_glyphs()
    spheres = sum(brain._picked_points.values(), list())
    assert len(spheres) == 0
    picked_points = brain.get_picked_points()
    for key in ("lh", "rh", "vol"):
        assert len(picked_points[key]) == 0

    # test picking a cell at random
    rng = np.random.default_rng(0)
    for idx, current_hemi in enumerate(hemi_str):
        assert len(spheres) == 0
        if current_hemi == "vol":
            current_mesh = brain._data.hemis["vol"].grid
            vertices = brain._data.hemis["vol"].vertices
            values = current_mesh.point_data["values"][vertices]
            cell_id = vertices[np.argmax(np.abs(values))]
        else:
            current_mesh = brain.layered_meshes[current_hemi]._polydata
            cell_id = rng.integers(0, current_mesh.n_cells)
        test_picker = TstVTKPicker(None, None, current_hemi, brain)
        assert brain._on_pick(test_picker, None) is None
        test_picker = TstVTKPicker(current_mesh, cell_id, current_hemi, brain)
        assert cell_id == test_picker.cell_id
        assert test_picker.point_id is None
        brain._on_pick(test_picker, None)
        brain._on_pick(test_picker, None)
        assert test_picker.point_id is not None
        picked_points = brain.get_picked_points()
        assert len(picked_points[current_hemi]) == 1
        assert picked_points[current_hemi][0] == test_picker.point_id
        spheres = sum(brain._picked_points.values(), list())
        assert len(spheres) > 0
        sphere = spheres[-1]
        vertex_id = sphere["vertex_id"]
        assert vertex_id == test_picker.point_id
        line = sphere["line"]
        del sphere

        hemi_prefix = current_hemi[0].upper()
        if current_hemi == "vol":
            assert hemi_prefix + ":" in line.get_label()
            assert "MNI" in line.get_label()
            continue  # the MNI conversion is more complex
        hemi_int = 0 if current_hemi == "lh" else 1
        mni = vertex_to_mni(
            vertices=vertex_id,
            hemis=hemi_int,
            subject=brain._subject,
            subjects_dir=brain._subjects_dir,
        )
        label = f"{hemi_prefix}:{str(vertex_id).ljust(6)} MNI: " + ", ".join(
            f"{m:5.1f}" for m in mni
        )

        assert line.get_label() == label

        # remove the sphere by clicking in its vicinity
        old_len = len(spheres)
        test_picker._actors = [s["actor"] for s in spheres]
        brain._on_pick(test_picker, None)
        spheres = sum(brain._picked_points.values(), list())
        assert len(spheres) < old_len

    if src == "vector":
        glyph_dataset = brain._data.hemis["lh"].glyph_dataset
        vertices = brain._data.hemis["lh"].vertices
        old_points = np.array(glyph_dataset.points)
        with pytest.warns(RuntimeWarning, match="Foci added with coordinates"):
            brain.set_surf("inflated")
        new_points = np.array(glyph_dataset.points)
        assert not np.allclose(old_points, new_points)
        assert_allclose(new_points, np.array(brain.geo["lh"].coords)[vertices])

    screenshot = brain.screenshot()
    screenshot_all = brain.screenshot(time_viewer=True)
    assert screenshot.shape[0] < screenshot_all.shape[0]
    # and the scraper for it (will close the instance)
    # only test one condition to save time
    if not (hemi == "rh" and src == "surface" and check_version("sphinx_gallery")):
        brain.close()
        return
    fnames = [str(tmp_path / f"temp_{ii}.png") for ii in range(2)]
    block_vars = dict(
        image_path_iterator=iter(fnames), example_globals=dict(brain=brain)
    )
    block = (
        "code",
        """
something
# brain.save_movie(time_dilation=1, framerate=1,
#                  interpolation='linear', time_viewer=True)
#
""",
        1,
    )
    gallery_conf = dict(
        src_dir=str(tmp_path),
        compress_images=[],
        image_srcset=[],
        matplotlib_animations=(False, None),
    )
    scraper = _BrainScraper()
    rst = scraper(block, block_vars, gallery_conf)
    assert brain.plotter is None  # closed
    gif_0 = fnames[0][:-3] + "gif"
    for fname in (gif_0, fnames[1]):
        fname = Path(fname)
        assert fname.stem in rst
        assert fname.is_file()
        img = image.imread(fname)
        assert_allclose(img.shape[1], screenshot.shape[1], atol=1)  # width
        assert img.shape[0] > screenshot.shape[0]  # larger height
        assert_allclose(img.shape[1], screenshot_all.shape[1], atol=1)
        assert_allclose(img.shape[0], screenshot_all.shape[0], atol=1)


@testing.requires_testing_data
def test_brain_native_trace_list(renderer_interactive_pyvistaqt, brain_gc):
    """Test the native Qt trace-list sidebar that replaces the mpl legend."""
    from qtpy.QtWidgets import QLabel

    brain = _create_testing_brain(hemi="lh", show_traces=True, initial_time=0)
    canvas = brain.mpl_canvas
    assert canvas._legend_in_figure is False
    trace_list = canvas._trace_list
    assert trace_list is not None

    def row_text(row):
        return row.findChild(QLabel, "trace_label").text()

    rows = trace_list._rows_layout
    row_lines = [rows.itemAt(i).widget()._line for i in range(rows.count())]
    assert row_lines == [
        line for line in canvas.axes.get_lines() if line is not brain.time_line
    ]

    # the auto-picked peak-activation vertex gets a friendly display label,
    # distinct from the underlying matplotlib line label
    peak_line = next(
        ln for ln in row_lines if brain._trace_meta.get(ln, (None,))[0] == "lh"
    )
    peak_row = rows.itemAt(row_lines.index(peak_line)).widget()
    assert row_text(peak_row) == f"Peak (LH) {brain._peak_vertices['lh']}"
    assert row_text(peak_row) != peak_line.get_label()

    # picking a new vertex should grow the sidebar to match, and the new
    # row's displayed label must be correct immediately -- this guards
    # against a real bug where the label lookup ran before the line was
    # tagged with its hemi/vertex_id, showing the raw label for one redraw
    picked = set(brain.get_picked_points()["lh"])
    n_verts = len(brain.geo["lh"].coords)
    vertex_id = next(v for v in range(n_verts) if v not in picked)
    # a removed trace's data limits linger until relim(), so picking must
    # rescale the y-axis to only the traces that are still there
    canvas.axes.plot([0], [1e6])[0].remove()
    ui_events.publish(brain, ui_events.VertexSelect(hemi="lh", vertex_id=vertex_id))
    assert canvas.axes.get_ylim()[1] < 1e6
    assert rows.count() == len(row_lines) + 1
    row = rows.itemAt(rows.count() - 1).widget()
    line = row._line
    assert str(vertex_id) in line.get_label()
    assert row_text(row) == f"LH {vertex_id}"

    # toggling a row hides the trace and its 3D glyph together, without
    # rebuilding the row list (sync() must skip unchanged trace sets --
    # the whole point of the native list was to stop rebuilding on every
    # update, which is what caused the original matplotlib-legend lag)
    assert line.get_visible()
    row._on_toggle()
    assert not line.get_visible()
    assert rows.itemAt(rows.count() - 1).widget() is row  # not rebuilt
    sphere = next(s[0] for s in brain._picked_points.values() if s[0]["line"] is line)
    assert not sphere["actor"].GetVisibility()
    row._on_toggle()
    assert line.get_visible()
    assert sphere["actor"].GetVisibility()
    assert rows.itemAt(rows.count() - 1).widget() is row  # still not rebuilt

    # hovering a row dims the other traces without disturbing the RMS
    # curve's own (deliberately non-default) alpha
    rms_line = next(
        ln for ln in canvas.axes.get_lines() if ln.get_label().startswith("RMS")
    )
    assert rms_line.get_alpha() == 0.5
    canvas.set_trace_highlight(line)
    assert line.get_alpha() == 1.0
    assert rms_line.get_alpha() == 0.25
    canvas.set_trace_highlight(None)
    assert rms_line.get_alpha() == 0.5  # restored, not clobbered to 1.0

    # hovering a *hidden* trace must not dim its still-visible siblings
    row._on_toggle()  # hide it again
    assert not line.get_visible()
    canvas.set_trace_highlight(line)
    assert rms_line.get_alpha() == 0.5  # untouched, not dimmed to 0.25
    row._on_toggle()

    # switching to Atlas/label mode and back to "None" must not shift trace
    # colors -- regression: clear_glyphs() used to drop RMS lines without
    # returning their color to brain.color_cycle, leaking a color (and
    # shifting every subsequent one) on each round trip. Only RMS/peak are
    # compared: the manually-added second pick above is legitimately not
    # restored by a mode switch, only the auto-picked peak vertex is.
    rms_colors = [ln.get_color() for ln in brain.rms]
    peak_color = peak_line.get_color()
    brain.widgets["annotation"].set_value("aparc")
    brain.widgets["annotation"].set_value("None")
    assert [ln.get_color() for ln in brain.rms] == rms_colors
    new_peak_line = next(iter(brain._picked_points.values()))[0]["line"]
    assert new_peak_line.get_color() == peak_color

    # the auto-picked "Peak" trace must follow the active overlay; use
    # decimated data with the same smoothing as the current widget value so
    # that select_data_key cannot rely on a smooth_mat computed as a side
    # effect of the smoothing spin box changing (regression: add_data updated
    # the data_key widget before set_data_smoothing, crashing on decimated
    # overlays)
    peak1 = brain._peak_vertices["lh"]
    vertices2 = brain._all_data["data"].hemis["lh"].vertices
    peak2 = int(vertices2[-1] if peak1 != vertices2[-1] else vertices2[-2])
    manual_vertex = next(v for v in (0, 1, 2) if v not in (peak1, peak2))
    ui_events.publish(brain, ui_events.VertexSelect(hemi="lh", vertex_id=manual_vertex))
    assert ("lh", manual_vertex) in brain._picked_points
    time = brain._all_data["data"].time
    array2 = np.zeros((len(vertices2), len(time)))
    array2[np.searchsorted(vertices2, peak2)] = 1.0
    brain.add_data(
        array2,
        fmin=0.0,
        fmid=0.5,
        fmax=1.0,
        vertices=vertices2,
        time=time,
        hemi="lh",
        colormap="hot",
        key="data2",
        smoothing_steps=0,  # match the smoothing widget's current value
        remove_existing=False,  # keep "data" around so we can switch back
    )
    assert brain._active_data_key == "data2"
    assert brain._peak_vertices["lh"] == peak2
    assert ("lh", peak2) in brain._picked_points
    assert ("lh", peak1) not in brain._picked_points
    assert ("lh", manual_vertex) in brain._picked_points  # manual pick untouched

    # switching back to the original overlay restores its peak
    brain.widgets["data_key"].set_value("data")
    assert brain._peak_vertices["lh"] == peak1
    assert ("lh", peak1) in brain._picked_points
    assert ("lh", peak2) not in brain._picked_points
    assert ("lh", manual_vertex) in brain._picked_points  # still untouched
    row_lines2 = [rows.itemAt(i).widget()._line for i in range(rows.count())]
    peak_row2 = next(
        rows.itemAt(i).widget()
        for i, ln in enumerate(row_lines2)
        if brain._trace_meta.get(ln, (None,))[0] == "lh"
        and brain._trace_meta[ln][1] == peak1
    )
    assert row_text(peak_row2) == f"Peak (LH) {peak1}"

    # an overlay peaking at the *same* vertex must still refresh the trace
    # data (regression: the unchanged-peak branch skipped the re-plot)
    peak_line1 = brain._picked_points[("lh", peak1)][0]["line"]
    y1 = peak_line1.get_ydata().copy()
    brain.add_data(
        2.0 * brain._all_data["data"].hemis["lh"].array,
        fmin=0.0,
        fmid=0.5,
        fmax=1.0,
        vertices=vertices2,
        time=time,
        hemi="lh",
        colormap="hot",
        key="data3",
        smoothing_steps=0,
        initial_time=0,  # match "data" so the peak vertex is the same
        remove_existing=False,
    )
    assert brain._peak_vertices["lh"] == peak1
    peak_line3 = brain._picked_points[("lh", peak1)][0]["line"]
    assert peak_line3 is peak_line1  # refreshed in place, not re-added
    assert_allclose(peak_line3.get_ydata(), 2.0 * y1)


@testing.requires_testing_data
def test_brain_time_line_blitting(renderer_interactive_pyvistaqt, brain_gc):
    """Test that moving the time line blits instead of redrawing the traces."""
    brain = _create_testing_brain(hemi="lh", show_traces=True, initial_time=0)
    canvas = brain.mpl_canvas
    assert canvas.canvas.supports_blit
    assert brain.time_line in canvas._blit._artists

    n_draws = list()
    canvas.canvas.mpl_connect("draw_event", lambda event: n_draws.append(event))
    brain.set_time(brain._times[-1])  # one redraw caches the background ...
    assert brain.time_line.get_xdata()[0] == brain._times[-1]
    assert canvas._blit._background is not None
    assert len(n_draws) == 1

    brain.set_time(brain._times[len(brain._times) // 2])  # ... then it only blits
    assert len(n_draws) == 1

    # a full redraw invalidates the background, and anything can be blitted
    text = canvas.axes.text(0, 0, "hello")
    canvas.add_blit_artist(text)
    canvas.update_blit_artists()  # the background was dropped, so this redraws
    assert len(n_draws) == 2

    canvas.remove_blit_artist(text)
    assert text not in canvas._blit._artists
    assert len(n_draws) == 3  # restored to the background by a full redraw
    brain.close()


def _send_mouse_move(widget, point, buttons=None):
    """Deliver a synthetic Qt mouse move (QTest.mouseMove warps the real cursor)."""
    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent
    from qtpy.QtWidgets import QApplication

    event = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(point),
        QPointF(widget.mapToGlobal(point)),
        QPointF(widget.mapToGlobal(point)),
        Qt.NoButton,
        Qt.NoButton if buttons is None else buttons,
        Qt.NoModifier,
    )
    QApplication.sendEvent(widget, event)
    QApplication.processEvents()


def _closest_vertex_point(brain, widget, hemi="lh"):
    """Return (vertex_id, widget point) of the mesh vertex nearest the camera."""
    rr = brain.layered_meshes[hemi]._polydata.points
    cam = np.array(brain.plotter.renderer.GetActiveCamera().GetPosition())
    vertex_id = int(np.argmin(np.linalg.norm(rr - cam, axis=1)))
    return vertex_id, _world_to_widget_point(brain, widget, rr[vertex_id])


def _world_to_widget_point(brain, widget, target):
    """Project a world coordinate to a Qt widget-local click position."""
    from qtpy.QtCore import QPoint

    ren = brain.plotter.renderer
    ren.SetWorldPoint(*target, 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    # Invert the Qt -> VTK event mapping, (x * scale, (height - y - 1) * scale).
    # Derive the per-axis scale from the render-window size (which QVTK sets to
    # round(scale * widget size)) rather than using devicePixelRatioF, which
    # can disagree with it on unusual HiDPI setups (e.g., macOS Intel CI).
    rw_w, rw_h = brain.plotter.render_window.GetSize()
    sx = rw_w / widget.width()
    sy = rw_h / widget.height()
    return QPoint(round(x / sx), round(widget.height() - 1 - y / sy))


@testing.requires_testing_data
@pytest.mark.parametrize("src", ["surface", "volume"])
def test_brain_click_picking(renderer_interactive_pyvistaqt, brain_gc, qtbot, src):
    """Test that clicking on the brain like a user adds and removes traces.

    Unlike the TstVTKPicker-based tests, this exercises the full event chain
    (Qt click -> VTK interactor -> FindPokedRenderer -> vtkCellPicker.Pick ->
    Brain._on_pick -> vertex glyph and trace), which broke silently when
    PyVista started giving the mapper an internal copy of the brain polydata.
    The surface case uses full-resolution data, whose lack of a smoothing
    matrix used to make _on_pick raise inside the VTK observer.
    """
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    # MNE_3D_BACKEND_TESTING hides all actors (so cameras never see any
    # bounds), but VTK only picks visible props, so show the cortex/volume
    # again and then fix the camera before clicking
    if src == "surface":
        hemi = "lh"
        # size: the time-viewer traces canvas and dock eat into the window,
        # and a roomy 3D viewport keeps the click targets many pixels big
        brain = Brain(
            "fsaverage", hemi=hemi, surf="inflated", size=600, subjects_dir=subjects_dir
        )
        n_verts = len(brain.geo[hemi].coords)
        brain.add_data(
            np.random.default_rng(0).random((n_verts, 2)),
            fmin=0.0,
            fmid=0.5,
            fmax=1.0,
            vertices=np.arange(n_verts),
            time=np.array([0.0, 1.0]),
            colormap="hot",
        )
        brain.setup_time_viewer(show_traces=True)
        assert brain.act_data_smooth[hemi][1] is None  # full-res data
        for mesh in brain.layered_meshes.values():
            mesh._actor.SetVisibility(True)
        brain.show_view("lateral")
    else:
        hemi = "vol"
        brain = _create_testing_brain(
            hemi="rh",
            src="volume",
            show_traces=0.5,
            initial_time=0,
            volume_options=None,  # for speed, don't upsample
        )
        brain._data.hemis[hemi].grid_volume_pos.SetVisibility(True)
        brain.plotter.reset_camera()
    with qtbot.waitExposed(brain.plotter.app_window):
        brain.show()
    widget = brain.plotter.interactor
    (peak_key,) = brain._picked_points  # the auto-picked peak vertex
    assert peak_key[0] == hemi
    if src == "surface":
        # the middle of the view, which the lateral view fills with brain
        point = widget.rect().center()
    else:
        # aim at the source point farthest from the peak so the click adds a
        # new vertex instead of hitting the already-picked one
        vertices = brain._data.hemis[hemi].vertices
        coords = brain._data.hemis[hemi].grid_coords[vertices]
        peak_pos = brain._data.hemis[hemi].grid_coords[peak_key[1]]
        target = coords[np.argmax(np.linalg.norm(coords - peak_pos, axis=1))]
        point = _world_to_widget_point(brain, widget, target)
    events = list()
    ui_events.subscribe(brain, "vertex_select", lambda event: events.append(event))
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, point)
    assert len(events) == 1
    assert events[0].hemi == hemi
    # regressions: source_id must be a scalar, not the masked array (vol), and
    # must come through despite the missing smooth_mat (full-res surface)
    assert isinstance(events[0].source_id, int | np.integer)
    assert len(brain._picked_points) == 2
    # clicking the new sphere removes it again; the sphere can be around a
    # single pixel at the default zoom (and projection rounding differs
    # across HiDPI setups), so zoom in on it first to make it unmissable
    new_key = next(key for key in brain._picked_points if key != peak_key)
    for sphere in sum(brain._picked_points.values(), list()):
        sphere["actor"].SetVisibility(True)
    center = np.array(brain._picked_points[new_key][0]["actor"].GetCenter())
    brain._renderer.set_camera(focalpoint=center, distance=40.0)
    brain._renderer._process_events()
    point = _world_to_widget_point(brain, widget, center)
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, point)
    assert list(brain._picked_points) == [peak_key]
    if src == "surface":
        # label mode must work with directly-passed data too: an stc gets
        # synthesized for extract_label_time_course, and the default extract
        # mode must be valid (not None) with src=None
        assert brain.label_extract_mode is not None
        brain.widgets["annotation"].set_value("aparc")
        assert brain.traces_mode == "label"
        assert brain.widgets["extract_mode"].get_value() == brain.label_extract_mode
        _, point = _closest_vertex_point(brain, widget)
        QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, point)
        assert len(brain._picked_patches[hemi]) == 1
    brain.close()


@testing.requires_testing_data
def test_brain_click_picking_label(renderer_interactive_pyvistaqt, brain_gc, qtbot):
    """Test label-mode picking, drag suppression, and shortcuts via Qt events.

    Covers the real event chain for traces_mode="label" (click toggles a
    label patch), the keyboard shortcuts registered with add_key_event, and
    that a press-move-release drag rotates the camera instead of picking
    (the _mouse_no_mvt suppression).
    """
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest

    brain = _create_testing_brain(
        hemi="lh", surf="white", show_traces="label", initial_time=0
    )
    assert brain.traces_mode == "label"
    # MNE_3D_BACKEND_TESTING hides all actors, but VTK only picks visible ones
    for mesh in brain.layered_meshes.values():
        mesh._actor.SetVisibility(True)
    brain.show_view("lateral")
    with qtbot.waitExposed(brain.plotter.app_window):
        brain.show()
    widget = brain.plotter.interactor
    _, point = _closest_vertex_point(brain, widget)
    # hovering with no prior click must not pick labels: the hover handlers
    # used to Pick() with the picker carrying the EndPickEvent observer, so
    # every hover movement acted like a click
    for dx in range(-40, 41, 10):
        _send_mouse_move(widget, point + QPoint(dx, 0))
    assert len(brain._picked_patches["lh"]) == 0
    brain.mpl_canvas.axes.plot([0], [1e6])[0].remove()  # stale limits, see above
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, point)
    assert len(brain._picked_patches["lh"]) == 1
    assert brain.mpl_canvas.axes.get_ylim()[1] < 1e6

    # the picked label's trace-list row gets a friendly display name/subtitle
    # instead of the raw internal label name (still available as the tooltip)
    label_id = brain._picked_patches["lh"][0]
    label = brain._annotation_labels["lh"][label_id]
    line = label._line
    assert brain._trace_display_label(line) == f"{label.name[:-3]} (LH)"
    # only the (decimated) source vertices within the label count
    n_vertices = np.intersect1d(label.vertices, brain._data.stc.vertices[0]).size
    assert 0 < n_vertices < len(label.vertices)
    assert brain._trace_display_subtitle(line) == (
        f"{n_vertices} vertices, mode: {brain.label_extract_mode}"
    )
    # only picking plots a trace: adding a label directly keeps its own color
    n_lines = len(brain.mpl_canvas.axes.get_lines())
    other = brain._annotation_labels["lh"][label_id - 1]
    brain.add_label(other, color="red")
    assert len(brain.mpl_canvas.axes.get_lines()) == n_lines
    overlay = brain.layered_meshes["lh"]._overlays[other.name]
    assert_array_equal(overlay._colormap[1], [255, 0, 0, 255])
    brain.layered_meshes["lh"].remove_overlay(other.name)

    # clicking the same label again removes it
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, point)
    assert len(brain._picked_patches["lh"]) == 0
    assert line not in brain._label_trace_meta
    # the clear-glyphs shortcut clears a picked label
    QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, point)
    assert len(brain._picked_patches["lh"]) == 1
    QTest.keyClick(widget, Qt.Key_C)
    assert len(brain._picked_patches["lh"]) == 0
    # auto-scaling and restore shortcuts
    fmax = brain._data.fmax
    QTest.keyClick(widget, Qt.Key_S)
    assert brain._data.fmax != fmax
    QTest.keyClick(widget, Qt.Key_R)
    assert brain._data.fmax == fmax
    # arrow keys rotate the camera
    azimuth = brain._renderer.get_camera(rigid=brain._rigid)[2]
    QTest.keyClick(widget, Qt.Key_Left)
    azimuth_moved = brain._renderer.get_camera(rigid=brain._rigid)[2]
    assert not np.isclose(azimuth_moved, azimuth, atol=1)
    # dragging (press, move, release) rotates the camera instead of picking
    _, point = _closest_vertex_point(brain, widget)
    QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, point)
    for offset in range(5, 30, 5):
        _send_mouse_move(widget, point + QPoint(offset, 0), buttons=Qt.LeftButton)
    QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, point + QPoint(25, 0))
    assert len(brain._picked_patches["lh"]) == 0  # suppressed by _mouse_no_mvt
    azimuth_dragged = brain._renderer.get_camera(rigid=brain._rigid)[2]
    assert not np.isclose(azimuth_dragged, azimuth_moved, atol=1)  # but rotated
    brain.close()


@pytest.mark.parametrize("src", ("surface", "volume"))
def test_brain_traces_colormap(renderer_interactive_pyvistaqt, brain_gc, src):
    """Test colormap selection."""
    brain = _create_testing_brain(
        hemi="lh",
        surf="white",
        src=src,
        show_traces=0.5,
        initial_time=0,
        n_time=5,
        diverging=True,
        volume_options=dict(resolution=None),  # for speed, don't upsample
        add_data_kwargs=dict(colorbar_kwargs=dict(n_labels=3)),
    )
    # mne_analyze should be chosen
    ctab = brain._data.ctable
    assert_array_equal(ctab[0], [0, 255, 255, 255])  # opaque cyan
    assert_array_equal(ctab[-1], [255, 255, 0, 255])  # opaque yellow
    assert_allclose(ctab[len(ctab) // 2], [128, 128, 128, 0], atol=3)
    if src == "volume":
        # A divergent MIP is one volume with the colors baked into the data, not
        # a MIP plus a MinIP: VTK does no depth intermixing between volume
        # actors, so a pair of them composites in the order they were added and
        # the negative half would hide the positive half from every angle.
        vol = brain._data.hemis["vol"]
        assert vol.grid_volume_neg is None
        grid = vol.grid
        values = np.asarray(grid.point_data["values"])
        rgba = np.asarray(grid.point_data["rgba"])
        # component 3 is the magnitude that the projection maximizes over, so
        # the larger |value| wins regardless of which one is nearer the camera
        fmax = brain._cmap_range[1]
        want = np.clip(np.abs(values) / fmax * 255, 0, 255)
        assert_allclose(rgba[:, 3], want, atol=1)
        # components 0-2 are literal color: warm for positive, cool for negative
        assert values.min() < 0 < values.max()
        pos, neg = rgba[np.argmax(values)], rgba[np.argmin(values)]
        assert pos[0] > pos[2]  # yellow end
        assert neg[2] > neg[0]  # cyan end
    brain.close()


# TODO: don't skip on Windows, see
# https://github.com/mne-tools/mne-python/pull/10935
# for some reason there is a dependency issue with ipympl even using pyvista
@pytest.mark.skipif(platform.system() == "Windows", reason="ipympl issue on Windows")
@testing.requires_testing_data
def test_brain_scraper(renderer_interactive_pyvistaqt, brain_gc, tmp_path):
    """Test a simple scraping example."""
    pytest.importorskip("sphinx_gallery")

    stc = read_source_estimate(fname_stc, subject="sample")
    size = (600, 400)
    brain = stc.plot(
        subjects_dir=subjects_dir,
        time_viewer=True,
        show_traces=True,
        hemi="split",
        size=size,
        views="lat",
    )
    fnames = [str(tmp_path / f"temp_{ii}.png") for ii in range(2)]
    block_vars = dict(
        image_path_iterator=iter(fnames), example_globals=dict(brain=brain)
    )
    block = ("code", "", 1)
    gallery_conf = dict(
        src_dir=str(tmp_path),
        compress_images=[],
        image_srcset=[],
        matplotlib_animations=(False, None),
    )
    scraper = _BrainScraper()
    rst = scraper(block, block_vars, gallery_conf)
    assert brain.plotter is None  # closed
    assert brain._cleaned
    del brain
    fname = Path(fnames[0])
    assert fname.stem in rst
    assert fname.is_file()
    img = image.imread(fname)
    w = img.shape[1]
    w0 = size[0]
    # On Linux+conda we get a width of 624, similar tweak in test_brain_init above
    assert np.isclose(w, w0, atol=30) or np.isclose(w, w0 * 2, atol=30), (
        f"w ∉ {{{w0}, {2 * w0}}}"
    )  # HiDPI


@testing.requires_testing_data
@pytest.mark.slowtest
def test_brain_linkviewer(renderer_interactive_pyvistaqt, brain_gc):
    """Test _LinkViewer primitives."""
    brain1 = _create_testing_brain(hemi="lh", show_traces=False)
    brain2 = _create_testing_brain(hemi="lh", show_traces="separate")
    brain1._times = brain1._times * 2
    with pytest.warns(RuntimeWarning, match="linking time"):
        _LinkViewer(
            [brain1, brain2],
            time=True,
            camera=False,
            colorbar=False,
            picking=False,
        )
    brain1.close()

    brain_data = _create_testing_brain(hemi="split", show_traces="vertex")
    link_viewer = _LinkViewer(
        [brain2, brain_data],
        time=True,
        camera=True,
        colorbar=True,
        picking=True,
    )
    link_viewer.leader.set_time(1)
    link_viewer.leader.set_time_point(0)
    link_viewer.leader.update_lut(fmin=0, fmid=0.5, fmax=1)
    link_viewer.leader.set_playback_speed(0.1)
    link_viewer.leader.toggle_playback()
    ui_events.publish(link_viewer.leader, ui_events.TimeChange(time=0))
    brain2.close()
    brain_data.close()


def test_calculate_lut():
    """Test brain's colormap functions."""
    colormap = "coolwarm"
    alpha = 1.0
    fmin = 0.0
    fmid = 0.5
    fmax = 1.0
    center = None
    calculate_lut(colormap, alpha=alpha, fmin=fmin, fmid=fmid, fmax=fmax, center=center)
    center = 0.0
    cmap = _get_cmap(colormap)
    calculate_lut(cmap, alpha=alpha, fmin=fmin, fmid=fmid, fmax=fmax, center=center)

    zero_alpha = np.array([1.0, 1.0, 1.0, 0])
    half_alpha = np.array([1.0, 1.0, 1.0, 0.5])
    atol = 1.5 / 256.0

    # fmin < fmid < fmax
    lut = calculate_lut(colormap, alpha, 1, 2, 3)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0) * zero_alpha, atol=atol)
    assert_allclose(lut[127], cmap(0.5), atol=atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)
    # divergent
    lut = calculate_lut(colormap, alpha, 0, 1, 2, 0)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0), atol=atol)
    assert_allclose(lut[63], cmap(0.25), atol=atol)
    assert_allclose(lut[127], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[192], cmap(0.75), atol=atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)

    # fmin == fmid == fmax
    lut = calculate_lut(colormap, alpha, 1, 1, 1)
    zero_alpha = np.array([1.0, 1.0, 1.0, 0])
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0) * zero_alpha, atol=atol)
    assert_allclose(lut[1], cmap(0.5), atol=atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)
    # divergent
    lut = calculate_lut(colormap, alpha, 0, 0, 0, 0)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0), atol=atol)
    assert_allclose(lut[127], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)

    # fmin == fmid < fmax
    lut = calculate_lut(colormap, alpha, 1, 1, 2)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0.0) * zero_alpha, atol=atol)
    assert_allclose(lut[1], cmap(0.5), atol=atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)
    # divergent
    lut = calculate_lut(colormap, alpha, 1, 1, 2, 0)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0), atol=atol)
    assert_allclose(lut[62], cmap(0.245), atol=atol)
    assert_allclose(lut[64], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[127], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[191], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[193], cmap(0.755), atol=atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)
    lut = calculate_lut(colormap, alpha, 0, 0, 1, 0)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0), atol=atol)
    assert_allclose(lut[126], cmap(0.25), atol=atol)
    assert_allclose(lut[127], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[129], cmap(0.75), atol=atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)

    # fmin < fmid == fmax
    lut = calculate_lut(colormap, alpha, 1, 2, 2)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0) * zero_alpha, atol=atol)
    assert_allclose(lut[-2], cmap(0.5), atol=atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)
    # divergent
    lut = calculate_lut(colormap, alpha, 1, 2, 2, 0)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0), atol=atol)
    assert_allclose(lut[1], cmap(0.25), atol=2 * atol)
    assert_allclose(lut[32], cmap(0.375) * half_alpha, atol=atol)
    assert_allclose(lut[64], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[127], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[191], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[223], cmap(0.625) * half_alpha, atol=atol)
    assert_allclose(lut[-2], cmap(0.7475), atol=2 * atol)
    assert_allclose(lut[-1], cmap(1.0), atol=2 * atol)
    lut = calculate_lut(colormap, alpha, 0, 1, 1, 0)
    assert lut.shape == (256, 4)
    assert_allclose(lut[0], cmap(0), atol=atol)
    assert_allclose(lut[1], cmap(0.25), atol=2 * atol)
    assert_allclose(lut[64], cmap(0.375) * half_alpha, atol=atol)
    assert_allclose(lut[127], cmap(0.5) * zero_alpha, atol=atol)
    assert_allclose(lut[191], cmap(0.625) * half_alpha, atol=atol)
    assert_allclose(lut[-2], cmap(0.75), atol=2 * atol)
    assert_allclose(lut[-1], cmap(1.0), atol=atol)

    with pytest.raises(ValueError, match=r".*fmin \(1\) <= fmid \(0\) <= fma"):
        calculate_lut(colormap, alpha, 1, 0, 2)


def test_auto_scalar_bar_fmt():
    """Test the automatic scalar bar tick-label format."""
    assert _auto_scalar_bar_fmt([0, 1]) == "%.3g"
    assert _auto_scalar_bar_fmt([-5, 5]) == "%.3g"
    assert _auto_scalar_bar_fmt([0, 0]) == "%.3g"
    assert _auto_scalar_bar_fmt([0, 4.2e-10]) == "%.2e"
    assert _auto_scalar_bar_fmt([-1e6, 1e6]) == "%.2e"


def _record_ui_event(event, events):
    events.append(event)


def test_remove_data_preserves_other_time_change_subscribers():
    """Test that Brain.remove_data only unsubscribes Brain._on_time_change."""
    renderer = SimpleNamespace(
        _update=lambda: None,
        _window_close_connect=lambda *args, **kwargs: None,
    )
    brain = Brain.__new__(Brain)
    brain._hash = id(brain)
    brain._all_data = {}
    brain.layered_meshes = {}
    brain._renderer = renderer

    received = []
    other_cb = partial(_record_ui_event, events=received)
    ui_events.subscribe(brain, "time_change", brain._on_time_change)
    ui_events.subscribe(brain, "time_change", other_cb)

    brain.remove_data()
    subscribers = ui_events._get_event_channel(brain).get("time_change", {})
    assert brain._on_time_change not in subscribers
    assert other_cb in subscribers

    ui_events.publish(brain, ui_events.TimeChange(time=0.5))
    assert [ev.time for ev in received] == [0.5]

    # Calling remove_data again when Brain._on_time_change is not subscribed
    # should neither warn nor remove other subscribers.
    brain.remove_data()
    subscribers = ui_events._get_event_channel(brain).get("time_change", {})
    assert other_cb in subscribers
    ui_events.publish(brain, ui_events.TimeChange(time=1.0))
    assert [ev.time for ev in received] == [0.5, 1.0]

    # When Brain._on_time_change is the only subscriber, the event entry is removed.
    brain_only = Brain.__new__(Brain)
    brain_only._hash = id(brain_only)
    brain_only._all_data = {}
    brain_only.layered_meshes = {}
    brain_only._renderer = renderer
    ui_events.subscribe(brain_only, "time_change", brain_only._on_time_change)
    brain_only.remove_data()
    assert "time_change" not in ui_events._get_event_channel(brain_only)


def test_brain_ui_events(renderer_interactive_pyvistaqt, brain_gc):
    """Test responding to Brain related UI events."""
    brain = _create_testing_brain(hemi="lh", show_traces="vertex")
    # each event must render once: a notebook backend redraws the whole scene
    renders, update = list(), brain._renderer._update
    brain._renderer._update = lambda: (renders.append(1), update())

    new_time = brain._times[-1]
    assert brain._current_time != new_time  # so this is a change
    ui_events.publish(brain, ui_events.TimeChange(time=new_time))
    assert brain._current_time == new_time
    assert len(renders) == 1

    ui_events.publish(brain, ui_events.VertexSelect(hemi="lh", vertex_id=1))
    assert 1 in brain.get_picked_points()["lh"]

    n_renders = len(renders)
    ui_events.publish(
        brain,
        ui_events.ColormapRange(
            kind="distributed_source_power", fmin=1, fmid=2, fmax=3, alpha=True
        ),
    )
    assert_array_equal(brain._data.ctable[:3, 3], [0, 2, 4])
    assert len(renders) == n_renders + 1

    # This event should be ignored.
    ui_events.publish(
        brain,
        ui_events.ColormapRange(
            kind="unknown_kind", fmin=10, fmid=11, fmax=12, alpha=True
        ),
    )
    # Should remain unchanged.
    assert_array_equal(brain._data.ctable[:3, 3], [0, 2, 4])

    # Test effect of vertex selection publishing.
    events = list()
    ui_events.subscribe(brain, "vertex_select", lambda event: events.append(event))

    mesh = brain.layered_meshes["lh"]._polydata
    faces = brain.geo["lh"].faces
    vertices = brain._data.hemis["lh"].vertices
    smooth_mat = brain.act_data_smooth["lh"][1]

    # each for existing and missing source vertex cases
    for is_source in (True, False):
        mask = np.isin(faces[:, 0], vertices)
        # select first vertex satisfying the condition
        cell_id = np.where(mask if is_source else ~mask)[0][0]
        vertex_id = faces[cell_id, 0]
        # make the selection
        n_events = len(events)
        brain._on_pick(TstVTKPicker(mesh, cell_id, "lh", brain), None)
        assert len(events) == n_events + 1
        event = events[-1]
        assert event.vertex_id == vertex_id
        row = smooth_mat[vertex_id, :]
        if is_source:
            assert event.source_id == row.argmax()
            assert vertices[event.source_id] == event.vertex_id
        else:
            assert row.sum() == 0
            assert event.source_id is None

    # Removing data should unsubscribe only Brain._on_time_change, leaving
    # other time_change subscribers (such as the time slider) intact.
    time_events = list()
    time_cb = partial(_record_ui_event, events=time_events)
    ui_events.subscribe(brain, "time_change", time_cb)
    brain.remove_data()
    subscribers = ui_events._get_event_channel(brain).get("time_change", {})
    assert brain._on_time_change not in subscribers
    assert time_cb in subscribers
    ui_events.publish(brain, ui_events.TimeChange(time=brain._times[0]))
    assert len(time_events) == 1

    brain.close()


def _create_testing_brain(
    hemi, surf="inflated", src="surface", size=300, n_time=5, diverging=False, **kwargs
):
    assert src in ("surface", "vector", "mixed", "volume")
    meth = "plot"
    if src in ("surface", "mixed"):
        sample_src = read_source_spaces(src_fname)
        klass = MixedSourceEstimate if src == "mixed" else SourceEstimate
    if src == "vector":
        fwd = read_forward_solution(fname_fwd)
        fwd = pick_types_forward(fwd, meg=True, eeg=False)
        evoked = read_evokeds(fname_evoked, baseline=(None, 0))[0]
        noise_cov = read_cov(fname_cov)
        free = make_inverse_operator(evoked.info, fwd, noise_cov, loose=1.0)
        stc = apply_inverse(evoked, free, pick_ori="vector")
        return stc.plot(
            subject=subject,
            hemi=hemi,
            size=size,
            subjects_dir=subjects_dir,
            colormap="auto",
            **kwargs,
        )
    if src in ("volume", "mixed"):
        vol_src = setup_volume_source_space(
            subject,
            7.0,
            mri="aseg.mgz",
            volume_label="Left-Cerebellum-Cortex",
            subjects_dir=subjects_dir,
            add_interpolator=False,
        )
        assert len(vol_src) == 1
        assert vol_src[0]["nuse"] == 150
        if src == "mixed":
            sample_src = sample_src + vol_src
        else:
            sample_src = vol_src
            klass = VolSourceEstimate
            meth = "plot_3d"
    assert sample_src.kind == src

    # dense version
    rng = np.random.default_rng(0)
    vertices = [s["vertno"] for s in sample_src]
    n_verts = sum(len(v) for v in vertices)
    stc_data = np.zeros(n_verts * n_time)
    stc_size = stc_data.size
    stc_data[(rng.random(stc_size // 20) * stc_size).astype(int)] = rng.random(
        stc_data.size // 20
    )
    stc_data = stc_data.reshape((n_verts, n_time), copy=False)
    if diverging:
        stc_data -= 0.5
    stc = klass(stc_data, vertices, 1, 1)

    clim = dict(kind="value", lims=[0.1, 0.2, 0.3])
    if diverging:
        clim["pos_lims"] = clim.pop("lims")

    brain_data = getattr(stc, meth)(
        subject=subject,
        hemi=hemi,
        surface=surf,
        size=size,
        subjects_dir=subjects_dir,
        colormap="auto",
        clim=clim,
        src=sample_src,
        smoothing_steps=0,
        **kwargs,
    )
    return brain_data


def test_foci_mapping(tmp_path, renderer_interactive_pyvistaqt):
    """Test mapping foci to the surface."""
    tiny_brain, _ = tiny(tmp_path)
    foci_coords = tiny_brain.geo["lh"].coords[:2] + 0.01
    tiny_brain.add_foci(foci_coords, map_surface="white")
    assert_array_equal(
        tiny_brain._foci_data["lh"]["foci"], tiny_brain.geo["lh"].coords[:2]
    )
