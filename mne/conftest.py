# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import gc
import inspect
import os
import os.path as op
import platform
import re
import shutil
import sys
import sysconfig
import warnings
import weakref
from collections import defaultdict
from contextlib import contextmanager, suppress
from pathlib import Path
from textwrap import dedent
from unittest import mock

import numpy as np
import pytest
from packaging.version import Version
from pytest import StashKey, register_assert_rewrite
from refleak.testing import Snapshot, assert_no_instances, gc_collect_once

# Any `assert` statements in our testing functions should be verbose versions
register_assert_rewrite("mne.utils._testing")

# ruff: noqa: E402
import mne
from mne import Epochs, create_info, make_fixed_length_epochs, pick_types, read_events
from mne._fiff.constants import FIFF
from mne._numba import has_numba
from mne.channels import read_layout
from mne.coreg import create_default_subject
from mne.datasets import testing
from mne.fixes import _compare_version
from mne.io import RawArray, read_raw_ctf, read_raw_fif, read_raw_nirx, read_raw_snirf
from mne.utils import (
    Bunch,
    _check_qt_version,
    _chmod_rw_R,
    _is_vtk,
    _pl,
    _record_warnings,
    _TempDir,
    _testing,
    numerics,
)
from mne.viz._figure import use_browser_backend

# data from sample dataset
test_path = testing.data_path(download=False)
s_path = op.join(test_path, "MEG", "sample")
fname_evoked = op.join(s_path, "sample_audvis_trunc-ave.fif")
fname_cov = op.join(s_path, "sample_audvis_trunc-cov.fif")
fname_fwd = op.join(s_path, "sample_audvis_trunc-meg-eeg-oct-4-fwd.fif")
fname_fwd_full = op.join(s_path, "sample_audvis_trunc-meg-eeg-oct-6-fwd.fif")
bem_path = op.join(test_path, "subjects", "sample", "bem")
fname_bem = op.join(bem_path, "sample-1280-bem.fif")
fname_aseg = op.join(test_path, "subjects", "sample", "mri", "aseg.mgz")
subjects_dir = op.join(test_path, "subjects")
fname_src = op.join(bem_path, "sample-oct-4-src.fif")
fname_trans = op.join(s_path, "sample_audvis_trunc-trans.fif")

ctf_dir = op.join(test_path, "CTF")
fname_ctf_continuous = op.join(ctf_dir, "testdata_ctf.ds")

nirx_path = test_path / "NIRx"
snirf_path = test_path / "SNIRF"
nirsport2 = nirx_path / "nirsport_v2" / "aurora_recording _w_short_and_acc"
nirsport2_snirf = snirf_path / "NIRx" / "NIRSport2" / "1.0.3" / "2021-05-05_001.snirf"
nirsport2_2021_9 = nirx_path / "nirsport_v2" / "aurora_2021_9"
nirsport2_20219_snirf = (
    snirf_path / "NIRx" / "NIRSport2" / "2021.9" / "2021-10-01_002.snirf"
)

# data from mne.io.tests.data
base_dir = op.join(op.dirname(__file__), "io", "tests", "data")
fname_raw_io = op.join(base_dir, "test_raw.fif")
fname_event_io = op.join(base_dir, "test-eve.fif")
fname_cov_io = op.join(base_dir, "test-cov.fif")
fname_evoked_io = op.join(base_dir, "test-ave.fif")
event_id, tmin, tmax = 1, -0.1, 1.0
vv_layout = read_layout("Vectorview-all")

collect_ignore = ["export/_brainvision.py", "export/_eeglab.py", "export/_edf_bdf.py"]


def pytest_configure(config: pytest.Config):
    """Configure pytest options."""
    # Markers
    # can be queried with `pytest --markers` for example
    for marker in (
        "slowtest: mark a test as slow",
        "ultraslowtest: mark a test as ultraslow or to be run rarely",
        "pgtest: mark a test as relevant for mne-qt-browser",
        "mne_c: mark a test as requiring the MNE-C command line tools",
        "freesurfer: mark a test as requiring the FreeSurfer command line tools",
        # used by PyVista's MNE integration tests (but also useful in some testing):
        "pvtest: mark a test as relevant for pyvista",
    ):
        config.addinivalue_line("markers", marker)

    # pytest-qt uses PYTEST_QT_API, but let's make it respect qtpy's QT_API
    # if present
    if os.getenv("PYTEST_QT_API") is None and os.getenv("QT_API") is not None:
        os.environ["PYTEST_QT_API"] = os.environ["QT_API"]

    # suppress:
    # Debugger warning: It seems that frozen modules are being used, which may
    # make the debugger miss breakpoints. Please pass -Xfrozen_modules=off
    # to python to disable frozen modules.
    if os.getenv("PYDEVD_DISABLE_FILE_VALIDATION") is None:
        os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"

    # https://numba.readthedocs.io/en/latest/reference/deprecation.html#deprecation-of-old-style-numba-captured-errors  # noqa: E501
    if "NUMBA_CAPTURED_ERRORS" not in os.environ:
        os.environ["NUMBA_CAPTURED_ERRORS"] = "new_style"

    # Cap the number of threads each pytest-xdist worker uses, adapted from SciPy
    if os.getenv("OMP_NUM_THREADS") is None:
        try:
            from threadpoolctl import threadpool_limits
        except Exception:
            pass
        else:
            xdist_worker_count = int(os.getenv("PYTEST_XDIST_WORKER_COUNT", "1"))
            max_threads = (os.cpu_count() or 2) // 2  # number of physical cores
            threads_per_worker = max(max_threads // xdist_worker_count, 1)
            # suppress e.g. AttributeError raised by older versions of OpenBLAS
            with suppress(Exception):
                threadpool_limits(threads_per_worker, user_api="blas")

    # Warnings
    # - Once SciPy updates not to have non-integer and non-tuple errors (1.2.0)
    #   we should remove them from here.
    # - This list should also be considered alongside reset_warnings in
    #   doc/conf.py.
    if os.getenv("MNE_IGNORE_WARNINGS_IN_TESTS", "") not in ("true", "1"):
        first_kind = "error"
    else:
        first_kind = "always"
    warning_lines = f"    {first_kind}::"
    warning_lines += r"""
    # matplotlib->traitlets (notebook)
    ignore:Passing unrecognized arguments to super.*:DeprecationWarning
    # notebook tests
    ignore:There is no current event loop:DeprecationWarning
    ignore:unclosed <socket\.socket:ResourceWarning
    ignore:unclosed event loop <:ResourceWarning
    # ignore if joblib is missing
    ignore:joblib not installed.*:RuntimeWarning
    # qdarkstyle
    ignore:.*Setting theme=.*:RuntimeWarning
    # nbclient
    ignore:Passing a schema to Validator\.iter_errors is deprecated.*:
    ignore:Unclosed context <zmq.asyncio.Context.*:ResourceWarning
    ignore:Jupyter is migrating its paths.*:DeprecationWarning
    ignore:datetime\.datetime\.utcnow\(\) is deprecated.*:DeprecationWarning
    ignore:Widget\..* is deprecated\.:DeprecationWarning
    ignore:.*is deprecated in pyzmq.*:DeprecationWarning
    ignore:The `ipykernel.comm.Comm` class has been deprecated.*:DeprecationWarning
    ignore:Proactor event loop does not implement:RuntimeWarning
    # PySide6
    ignore:Enum value .* is marked as deprecated:DeprecationWarning
    ignore:Function.*is marked as deprecated, please check the documentation.*:DeprecationWarning
    ignore:Failed to disconnect.*:RuntimeWarning
    # pkg_resources usage bug
    ignore:Implementing implicit namespace packages.*:DeprecationWarning
    ignore:Deprecated call to `pkg_resources.*:DeprecationWarning
    ignore:pkg_resources is deprecated as an API.*:DeprecationWarning
    # numpy distutils used by SciPy
    ignore:(\n|.)*numpy\.distutils` is deprecated since NumPy(\n|.)*:DeprecationWarning
    ignore:datetime\.utcfromtimestamp.*is deprecated:DeprecationWarning
    # tqdm (Fedora)
    ignore:.*'tqdm_asyncio' object has no attribute 'last_print_t':pytest.PytestUnraisableExceptionWarning
    # Matplotlib->tz
    ignore:datetime.datetime.utcfromtimestamp.*:DeprecationWarning
    # pandas
    ignore:Python binding for RankQuantileOptions.*:
    # pyvista <-> NumPy 2.0
    ignore:__array_wrap__ must accept context and return_scalar arguments.*:DeprecationWarning
    # pyvista <-> VTK dev
    ignore:Call to deprecated method Get.*:DeprecationWarning
    # quantities via neo
    ignore:The 'copy' argument in Quantity is deprecated.*:
    # debugpy uses deprecated matplotlib API
    ignore:The (non_)?interactive_bk attribute was deprecated.*:
    # SWIG (via OpenMEEG)
    ignore:.*builtin type swigvarlink has no.*:DeprecationWarning
    # eeglabio
    ignore:numpy\.core\.records is deprecated.*:DeprecationWarning
    # joblib
    ignore:process .* is multi-threaded, use of fork/exec.*:DeprecationWarning
    # raising in loky's manager thread kills it and hangs Parallel
    always::UserWarning:joblib\.
    # sklearn
    ignore:Python binding for RankQuantileOptions.*:RuntimeWarning
    ignore:.*The `disp` and `iprint` options of the L-BFGS-B solver.*:DeprecationWarning
    # matplotlib<->nilearn
    ignore:[\S\s]*You are using the 'agg' matplotlib backend[\S\s]*:UserWarning
    # matplotlib<->pyparsing
    ignore:^'.*' argument is deprecated, use '.*'$:DeprecationWarning
    ignore:^'.*' deprecated - use '.*'$:DeprecationWarning
    # dipy
    ignore:'where' used without 'out', expect .*:UserWarning
    # VTK <-> NumPy 2.5 (https://gitlab.kitware.com/vtk/vtk/-/merge_requests/12796)
    # nitime <-> NumPy 2.5 (https://github.com/nipy/nitime/pull/236)
    ignore:Setting the shape on a NumPy array has been deprecated.*:DeprecationWarning
    ignore:Implicitly cleaning up.*:ResourceWarning
    # Scipy deprecation warning via sklearn (present as of sklearn 1.10.dev0 2026-09-31)
    ignore:(bsr|coo|csc|csr|dia|dok|lil)_matrix is being replaced by \1_array
    """  # noqa: E501
    for warning_line in warning_lines.split("\n"):
        warning_line = warning_line.strip()
        if warning_line and not warning_line.startswith("#"):
            config.addinivalue_line("filterwarnings", warning_line)
    try:
        import pandas
    except Exception:
        pass
    else:
        if Version(pandas.__version__) >= Version("3.1.0.dev0"):
            # TODO VERSION once statsmodels dev has updated for pip-pre
            # (failing as of 2026/08/05)
            config.addinivalue_line(
                "filterwarnings",
                "ignore:"
                ".+ is deprecated and will be removed in a future version.*:"
                "pandas.errors.Pandas4Warning:statsmodels",
            )

    # Deal with pytest-qt -- everything should already be skipped for example by not
    # having pyvistaqt installed, so we just need to take care of defining dummy
    # fixture(s)
    if not config.pluginmanager.hasplugin("pytest-qt"):  # just 3.14t for now

        @pytest.fixture(scope="session")
        def qtbot():
            pytest.skip("Requires pytest-qt")

        globals()["qtbot"] = qtbot
        globals()["qapp"] = qtbot


def pytest_collection_modifyitems(items: list[pytest.Item]):
    """Add slowtest marker automatically to anything marked ultraslow."""
    for item in items:
        if len(list(item.iter_markers("ultraslowtest"))):
            item.add_marker(pytest.mark.slowtest)


# Have to be careful with autouse=True, but this is just an int comparison
# so it shouldn't really add appreciable overhead
@pytest.fixture(autouse=True)
def check_verbose(request):
    """Set to the default logging level to ensure it's tested properly."""
    starting_level = mne.utils.logger.level
    yield
    # ensures that no tests break the global state
    try:
        assert mne.utils.logger.level == starting_level
    except AssertionError:
        pytest.fail(
            ".".join([request.module.__name__, request.function.__name__])
            + " modifies logger.level"
        )


@pytest.fixture(autouse=True)
def _track_request(request):
    """Make the running test's fixtures reachable from plain helper functions.

    Used by ``mne.utils._testing._pytest_tmp_path``; nothing is instantiated
    here, so tests that never ask for it do not get a ``tmp_path`` directory.
    """
    _testing._current_pytest_request = request
    yield
    _testing._current_pytest_request = None


@pytest.fixture(autouse=True)
def close_all():
    """Close all matplotlib plots, regardless of test status."""
    # This adds < 1 µS in local testing, and we have ~2500 tests, so ~2 ms max
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


# Only need to check GIL status if it's on a freethreaded build
_NEED_CHECK_GIL = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


@pytest.fixture(autouse=True)
def gil_disabled(request):
    """Check to see if the GIL is enabled when it shouldn't be."""
    # only fail once, as soon as possible
    yield

    global _NEED_CHECK_GIL

    if not _NEED_CHECK_GIL:
        return

    if sys._is_gil_enabled():
        _NEED_CHECK_GIL = False  # only fail once, as soon as possible
        pytest.fail(
            f"{request.module.__name__}.{request.function.__name__}: "
            "The GIL has been re-enabled during. A C extension that does not declare "
            "Py_MOD_GIL_NOT_USED was loaded during the test session."
        )


@pytest.fixture(autouse=True)
def add_mne(doctest_namespace):
    """Add mne to the namespace."""
    doctest_namespace["mne"] = mne


@pytest.fixture(scope="function")
def verbose_debug():
    """Run a test with debug verbosity."""
    with mne.utils.use_log_level("debug"):
        yield


@pytest.fixture(scope="session", autouse=True)
def qt_config():
    """Configure the Qt backend for viz tests."""
    os.environ["_MNE_BROWSER_NO_BLOCK"] = "true"
    if "_MNE_BROWSER_BACK" not in os.environ:
        os.environ["_MNE_BROWSER_BACK"] = "true"


@pytest.fixture(scope="session", autouse=True)
def matplotlib_config():
    """Configure matplotlib for viz tests."""
    import matplotlib
    from matplotlib import cbook

    # Allow for easy interactive debugging with a call like:
    #
    #     $ MNE_MPL_TESTING_BACKEND=Qt5Agg pytest mne/viz/tests/test_raw.py -k annotation -x --pdb  # noqa: E501
    #
    try:
        want = os.environ["MNE_MPL_TESTING_BACKEND"]
    except KeyError:
        want = "agg"  # don't pop up windows
    with warnings.catch_warnings(record=True):  # ignore warning
        warnings.filterwarnings("ignore")
        matplotlib.use(want, force=True)
    import matplotlib.pyplot as plt

    assert plt.get_backend() == want
    # overwrite some params that can horribly slow down tests that
    # users might have changed locally (but should not otherwise affect
    # functionality)
    plt.ioff()
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["figure.raise_window"] = False

    # Make sure that we always reraise exceptions in handlers
    orig = cbook.CallbackRegistry

    class CallbackRegistryReraise(orig):
        def __init__(self, exception_handler=None, signals=None):
            super().__init__(exception_handler)

    cbook.CallbackRegistry = CallbackRegistryReraise


@pytest.fixture(scope="session")
def azure_windows():
    """Determine if running on Azure Windows."""
    return (
        os.getenv("AZURE_CI_WINDOWS", "false").lower() == "true"
        and platform.system() == "Windows"
    )


# Read the raw file only once per session; the ``raw_orig``/``raw`` fixtures hand
# out independent ``.copy()``s (much faster than re-reading, esp. after picking).
@pytest.fixture(scope="session")
def _raw_orig_session():
    return read_raw_fif(fname_raw_io, preload=True)


@pytest.fixture(scope="session")
def _raw_session(_raw_orig_session):
    raw = _raw_orig_session.copy()
    # Throws a warning about a changed unit.
    with pytest.warns(RuntimeWarning, match="unit"):
        raw.set_channel_types({raw.ch_names[0]: "ias"})
    raw.pick(raw.ch_names[:9])
    raw.info.normalize_proj()  # Fix projectors after subselection
    return raw


@pytest.fixture(scope="function")
def raw_orig(_raw_orig_session):
    """Get raw data without any change to it from mne.io.tests.data."""
    return _raw_orig_session.copy()


@pytest.fixture(scope="function")
def raw(_raw_session):
    """
    Get raw data and pick channels to reduce load for testing.

    (from mne.io.tests.data)
    """
    return _raw_session.copy()


@pytest.fixture(scope="function")
def raw_ctf():
    """Get ctf raw data from mne.io.tests.data."""
    raw_ctf = read_raw_ctf(fname_ctf_continuous, preload=True)
    return raw_ctf


@pytest.fixture(scope="function")
def raw_spectrum(raw):
    """Get raw with power spectral density computed from mne.io.tests.data."""
    return raw.compute_psd()


@pytest.fixture(scope="function")
def events():
    """Get events from mne.io.tests.data."""
    return read_events(fname_event_io)


def _get_epochs(stop=5, meg=True, eeg=False, n_chan=20):
    """Get epochs."""
    raw = read_raw_fif(fname_raw_io)
    events = read_events(fname_event_io)
    picks = pick_types(
        raw.info, meg=meg, eeg=eeg, stim=False, ecg=False, eog=False, exclude="bads"
    )
    # Use a subset of channels for plotting speed
    picks = np.round(np.linspace(0, len(picks) + 1, n_chan)).astype(int)
    with pytest.warns(RuntimeWarning, match="projection"):
        epochs = Epochs(
            raw,
            events[:stop],
            event_id,
            tmin,
            tmax,
            picks=picks,
            proj=False,
            preload=False,
        )
    epochs.info.normalize_proj()  # avoid warnings
    return epochs


@pytest.fixture()
def epochs():
    """
    Get minimal, pre-loaded epochs data suitable for most tests.

    (from mne.io.tests.data)
    """
    return _get_epochs().load_data()


@pytest.fixture()
def epochs_unloaded():
    """Get minimal, unloaded epochs data from mne.io.tests.data."""
    return _get_epochs()


@pytest.fixture()
def epochs_full():
    """Get full, preloaded epochs from mne.io.tests.data."""
    return _get_epochs(None).load_data()


@pytest.fixture()
def epochs_spectrum():
    """Get epochs with power spectral density computed from mne.io.tests.data."""
    return _get_epochs().load_data().compute_psd()


@pytest.fixture()
def epochs_tfr():
    """Get an EpochsTFR computed from mne.io.tests.data."""
    epochs = _get_epochs().load_data()
    return epochs.compute_tfr(method="morlet", freqs=np.linspace(20, 40, num=5))


@pytest.fixture()
def average_tfr(epochs_tfr):
    """Get an AverageTFR computed by averaging an EpochsTFR (this is small & fast)."""
    return epochs_tfr.average()


@pytest.fixture()
def full_average_tfr(full_evoked):
    """Get an AverageTFR computed from Evoked.

    This is slower than the `average_tfr` fixture, but a few TFR.plot_* tests need it.
    """
    return full_evoked.compute_tfr(method="morlet", freqs=np.linspace(20, 40, num=5))


@pytest.fixture()
def raw_tfr(raw):
    """Get a RawTFR computed from mne.io.tests.data."""
    return raw.compute_tfr(method="morlet", freqs=np.linspace(20, 40, num=5))


@pytest.fixture()
def epochs_empty():
    """Get empty epochs from mne.io.tests.data."""
    epochs = _get_epochs(meg=True, eeg=True).load_data()
    with pytest.warns(RuntimeWarning, match="were dropped"):
        epochs.drop_bad(reject={"mag": 1e-20})

    return epochs


@pytest.fixture(scope="session", params=[testing._pytest_param()])
def _full_evoked():
    # This is session scoped, so be sure not to modify its return value (use
    # `full_evoked` fixture instead)
    return mne.read_evokeds(fname_evoked, condition="Left Auditory", baseline=(None, 0))


@pytest.fixture(scope="session", params=[testing._pytest_param()])
def _evoked(_full_evoked):
    # This is session scoped, so be sure not to modify its return value (use `evoked`
    # fixture instead)
    return _full_evoked.copy().crop(0, 0.2)


@pytest.fixture()
def evoked(_evoked):
    """Get truncated evoked data."""
    return _evoked.copy()


@pytest.fixture()
def full_evoked(_full_evoked):
    """Get full-duration evoked data (needed for, e.g., testing TFR)."""
    return _full_evoked.copy()


@pytest.fixture(scope="function", params=[testing._pytest_param()])
def noise_cov():
    """Get a noise cov from the testing dataset."""
    return mne.read_cov(fname_cov)


@pytest.fixture
def noise_cov_io():
    """Get noise-covariance (from mne.io.tests.data)."""
    return mne.read_cov(fname_cov_io)


@pytest.fixture(scope="function")
def bias_params_free(evoked, noise_cov):
    """Provide inputs for free bias functions."""
    fwd = mne.read_forward_solution(fname_fwd)
    return _bias_params(evoked, noise_cov, fwd)


@pytest.fixture(scope="function")
def bias_params_fixed(evoked, noise_cov):
    """Provide inputs for fixed bias functions."""
    fwd = mne.read_forward_solution(fname_fwd)
    mne.convert_forward_solution(fwd, force_fixed=True, surf_ori=True, copy=False)
    return _bias_params(evoked, noise_cov, fwd)


def _bias_params(evoked, noise_cov, fwd):
    evoked.pick(picks=["meg", "eeg"])
    # restrict to limited set of verts (small src here) and one hemi for speed
    vertices = [fwd["src"][0]["vertno"].copy(), []]
    stc = mne.SourceEstimate(
        np.zeros((sum(len(v) for v in vertices), 1)), vertices, 0, 1
    )
    fwd = mne.forward.restrict_forward_to_stc(fwd, stc)
    assert fwd["sol"]["row_names"] == noise_cov["names"]
    assert noise_cov["names"] == evoked.ch_names
    evoked = mne.EvokedArray(fwd["sol"]["data"].copy(), evoked.info)
    data_cov = noise_cov.copy()
    data = fwd["sol"]["data"] @ fwd["sol"]["data"].T
    data *= 1e-14  # 100 nAm at each source, effectively (1e-18 would be 1 nAm)
    # This is rank-deficient, so let's make it actually positive semidefinite
    # by regularizing a tiny bit
    data.flat[:: data.shape[0] + 1] += mne.make_ad_hoc_cov(evoked.info)["data"]
    # Do our projection
    proj, _, _ = mne._fiff.proj.make_projector(data_cov["projs"], data_cov["names"])
    data = proj @ data @ proj.T
    data_cov["data"][:] = data
    assert data_cov["data"].shape[0] == len(noise_cov["names"])
    want = np.arange(fwd["sol"]["data"].shape[1])
    if not mne.forward.is_fixed_orient(fwd):
        want //= 3
    return evoked, fwd, noise_cov, data_cov, want


@pytest.fixture
def triaxial_raw():
    """Create a small triaxial OPM raw for regression tests."""
    ch_names = ["OPM001", "OPM002", "OPM003", "OPM004", "OPM005", "OPM006"]
    info = create_info(ch_names, 1000.0, ch_types="mag")
    positions = np.array(
        [
            [0.03, 0.00, 0.05],
            [0.03, 0.00, 0.05],
            [0.03, 0.00, 0.05],
            [-0.03, 0.00, 0.05],
            [-0.03, 0.00, 0.05],
            [-0.03, 0.00, 0.05],
        ]
    )
    orientations = np.array(
        [
            [0.5145, 0.0000, 0.8575],
            [0.0000, 1.0000, 0.0000],
            [0.0000, 0.0000, 1.0000],
            [-0.5145, 0.0000, 0.8575],
            [0.0000, 1.0000, 0.0000],
            [0.0000, 0.0000, 1.0000],
        ]
    )
    with info._unlock():
        for idx, ch in enumerate(info["chs"]):
            ch["coil_type"] = FIFF.FIFFV_COIL_FIELDLINE_OPM_MAG_GEN1
            ch["loc"][:3] = positions[idx]
            ch["loc"][9:12] = orientations[idx]
    rng = np.random.default_rng(0)
    data = rng.standard_normal((len(ch_names), 2000))
    return RawArray(data, info, verbose="error")


@pytest.fixture
def triaxial_evoked(triaxial_raw):
    """Create a small triaxial OPM evoked for regression tests."""
    return make_fixed_length_epochs(triaxial_raw).average()


@pytest.fixture
def garbage_collect(request):
    """Garbage collect on exit."""
    yield
    gc_collect_once(request)


@pytest.fixture
def mpl_backend(garbage_collect):
    """Use for epochs/ica when not implemented with pyqtgraph yet."""
    with use_browser_backend("matplotlib") as backend:
        yield backend
        backend._close_all()


def _check_pyqtgraph(request):
    # Check Qt
    qt_version, api = _check_qt_version(return_api=True)
    if (not qt_version) or _compare_version(qt_version, "<", "5.12"):
        pytest.skip(
            f"Qt API {api} has version {qt_version} but pyqtgraph needs >= 5.12!"
        )
    try:
        import mne_qt_browser  # noqa: F401
    except Exception:
        pytest.skip("Requires mne_qt_browser")


@pytest.fixture
def pg_backend(request, garbage_collect):
    """Use for pyqtgraph-specific test-functions."""
    _check_pyqtgraph(request)
    from mne_qt_browser._pg_figure import MNEQtBrowser

    with use_browser_backend("qt") as backend:
        backend._close_all()
        # Snapshot rather than assert_no_instances: when a test fails, pytest
        # keeps its traceback (for reporting), which keeps that test's frame
        # and hence its browser alive. Requiring *zero* browsers would then
        # blame the next test that uses this fixture for a browser it never
        # created, turning one real failure into a cascade of errors. Only
        # report browsers this test itself leaked. Snapshot pins nothing alive.
        # freeze=True: see brain_gc for why, and for the thaw() discipline it
        # obliges us to.
        snap = Snapshot(MNEQtBrowser, freeze=True)
        try:
            yield backend
            backend._close_all()
            # This shouldn't be necessary, but let's make sure nothing is stale
            import mne_qt_browser

            mne_qt_browser._browser_instances.clear()
            if not _test_passed(request):
                return
            snap.assert_no_new(f"Closure of {request.node.name}", request=request)
        finally:
            snap.thaw()  # no-op once assert_no_new() has thawed


@pytest.fixture(
    params=[
        "matplotlib",
        pytest.param("qt", marks=pytest.mark.pgtest),
    ]
)
def browser_backend(request, garbage_collect, monkeypatch):
    """Parametrizes the name of the browser backend."""
    backend_name = request.param
    if backend_name == "qt":
        _check_pyqtgraph(request)
    with use_browser_backend(backend_name) as backend:
        backend._close_all()
        monkeypatch.setenv("MNE_BROWSE_RAW_SIZE", "10,10")
        # Unify theme across dev setups (regardless of current light/dark mode)
        monkeypatch.setenv("MNE_BROWSER_THEME", "light")
        yield backend
        backend._close_all()
        if backend_name == "qt":
            # This shouldn't be necessary, but let's make sure nothing is stale
            import mne_qt_browser

            mne_qt_browser._browser_instances.clear()


@pytest.fixture(
    params=[
        pytest.param("pyvistaqt", marks=pytest.mark.pvtest),
        pytest.param("offscreen", marks=pytest.mark.pvtest),
        pytest.param("notebook_js", marks=pytest.mark.pvtest),
    ]
)
def renderer(request, options_3d, garbage_collect):
    """Yield the 3D backends."""
    with _use_backend(request.param, interactive=False) as renderer:
        yield renderer


@pytest.fixture(params=[pytest.param("pyvistaqt", marks=pytest.mark.pvtest)])
def renderer_pyvistaqt(request, options_3d, garbage_collect):
    """Yield the PyVista backend."""
    with _use_backend(request.param, interactive=False) as renderer:
        yield renderer


@pytest.fixture(params=[pytest.param("offscreen", marks=pytest.mark.pvtest)])
def renderer_offscreen(request, options_3d, garbage_collect):
    """Yield the offscreen PyVista backend."""
    with _use_backend(request.param, interactive=False) as renderer:
        yield renderer


@pytest.fixture(params=[pytest.param("notebook", marks=pytest.mark.pvtest)])
def renderer_notebook(request, options_3d):
    """Yield the 3D notebook renderer."""
    with _use_backend(request.param, interactive=False) as renderer:
        yield renderer


@pytest.fixture(params=[pytest.param("notebook_js", marks=pytest.mark.pvtest)])
def renderer_lite(request, options_3d):
    """Yield the JupyterLite (vtk.js) renderer alone, for its own tests."""
    with _use_backend(request.param, interactive=False) as renderer:
        yield renderer


@pytest.fixture(params=[pytest.param("pyvistaqt", marks=pytest.mark.pvtest)])
def renderer_interactive_pyvistaqt(request, options_3d, qt_windows_closed):
    """Yield the interactive PyVista backend."""
    with _use_backend(request.param, interactive=True) as renderer:
        yield renderer


@pytest.fixture(params=[pytest.param("pyvistaqt", marks=pytest.mark.pvtest)])
def renderer_interactive(request, options_3d):
    """Yield the interactive 3D backends."""
    with _use_backend(request.param, interactive=True) as renderer:
        yield renderer


@contextmanager
def _use_backend(backend_name, interactive):
    import matplotlib

    from mne.viz.backends.renderer import _use_test_3d_backend

    # Capture the matplotlib backend up front: for the notebook backend,
    # _check_skip_backend() imports ipympl, which switches matplotlib to
    # module://ipympl.backend_nbagg (and does not switch it back). Under that
    # backend pyplot mis-tracks figures in Gcf, so every later matplotlib
    # figure-count test (in other modules) fails. Restore it on teardown.
    mpl_backend = matplotlib.get_backend()
    _check_skip_backend(backend_name)
    from mne.viz.backends import renderer

    # use_3d_backend only puts a backend back if one was already selected, so
    # the first renderer test of a session would otherwise decide the backend
    # every later test inherits; the JupyterLite one draws for a browser, so
    # that must never be it
    was = (renderer.MNE_3D_BACKEND, renderer.backend)
    try:
        # pyvista-js Plotter.show() opens a browser tab when not in IPython
        with (
            mock.patch("webbrowser.open"),
            _use_test_3d_backend(backend_name, interactive=interactive),
        ):
            try:
                yield renderer
            finally:
                renderer.backend._close_all()
    finally:
        renderer.MNE_3D_BACKEND, renderer.backend = was
        if matplotlib.get_backend() != mpl_backend:
            matplotlib.use(mpl_backend, force=True)


def _check_skip_backend(name):
    from mne.viz.backends._utils import _notebook_vtk_works

    if name == "notebook_js":
        # draws with vtk.js in a browser: no VTK, no Qt, no ffmpeg
        pytest.importorskip("pyvista_js")
        # ... but the same ipywidgets GUI as the notebook backend
        pytest.importorskip("ipympl")
        pytest.importorskip("ipyevents")
        return
    pytest.importorskip("pyvista")
    pytest.importorskip("imageio_ffmpeg")
    if name == "pyvistaqt":
        pytest.importorskip("pyvistaqt")
        if not _check_qt_version():
            pytest.skip("Test skipped, requires Qt.")
    elif name == "offscreen":
        pass  # draws with a plain pyvista.Plotter: nothing else to need
    else:
        assert name == "notebook", name
        pytest.importorskip("jupyter")
        pytest.importorskip("ipympl")
        pytest.importorskip("ipyevents")
        pytest.importorskip("trame")
        pytest.importorskip("trame_vtk")
        pytest.importorskip("trame_vuetify")
        if not _notebook_vtk_works():
            pytest.skip("Test skipped, requires working notebook vtk")


@pytest.fixture(scope="session")
def pixel_ratio(qapp):
    """Get the pixel ratio."""
    # _check_qt_version will init an app for us, so no need for us to do it
    if not _check_qt_version():
        return 1.0
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QMainWindow

    qapp.processEvents()
    window = QMainWindow()
    window.setAttribute(Qt.WA_DeleteOnClose, True)
    ratio = float(window.devicePixelRatio())
    window.close()
    return ratio


@pytest.fixture(scope="function", params=[testing._pytest_param()])
def subjects_dir_tmp(tmp_path):
    """Copy the MNE-testing-data ``sample`` subject to a temp dir."""
    # Only "sample" is copied: it is ~200 MB on its own, and no user of this
    # fixture needs "fsaverage".
    shutil.copytree(op.join(subjects_dir, "sample"), str(tmp_path / "sample"))
    _chmod_rw_R(tmp_path)
    return str(tmp_path)


@pytest.fixture(params=[testing._pytest_param()])
def subjects_dir_tmp_few(tmp_path):
    """Copy fewer files to a tmp_path."""
    subjects_path = tmp_path / "subjects"
    os.mkdir(subjects_path)
    # add fsaverage
    create_default_subject(subjects_dir=subjects_path, fs_home=test_path, verbose=True)
    # add sample (with few files)
    sample_path = subjects_path / "sample"
    os.makedirs(sample_path / "bem")
    for dirname in ("mri", "surf"):
        shutil.copytree(
            test_path / "subjects" / "sample" / dirname, sample_path / dirname
        )
    _chmod_rw_R(subjects_path)
    return subjects_path


# Scoping these as session will make things faster, but need to make sure
# not to modify them in-place in the tests, so keep them private
@pytest.fixture(scope="session", params=[testing._pytest_param()])
def _evoked_cov_sphere(_evoked):
    """Compute a small evoked/cov/sphere combo for use with forwards."""
    evoked = _evoked.copy().pick(picks="meg")
    evoked.pick(evoked.ch_names[::4])
    assert len(evoked.ch_names) == 77
    cov = mne.read_cov(fname_cov)
    sphere = mne.make_sphere_model(
        (0.0, 0.0, 0.04), 0.1, relative_radii=(0.995, 0.997, 0.998, 1.0)
    )
    return evoked, cov, sphere


@pytest.fixture(scope="session")
def _fwd_surf(_evoked_cov_sphere):
    """Compute a forward for a surface source space."""
    evoked, _, sphere = _evoked_cov_sphere
    src_surf = mne.read_source_spaces(fname_src)
    return mne.make_forward_solution(
        evoked.info, fname_trans, src_surf, sphere, mindist=5.0
    )


@pytest.fixture(scope="session")
def _fwd_subvolume(_evoked_cov_sphere):
    """Compute a forward for a surface source space."""
    pytest.importorskip("nibabel")
    evoked, _, sphere = _evoked_cov_sphere
    volume_labels = ["Left-Cerebellum-Cortex", "right-Cerebellum-Cortex"]
    with pytest.raises(ValueError, match=r"Did you mean one of \['Right-Cere"):
        mne.setup_volume_source_space(
            "sample", pos=20.0, volume_label=volume_labels, subjects_dir=subjects_dir
        )
    volume_labels[1] = "R" + volume_labels[1][1:]
    src_vol = mne.setup_volume_source_space(
        "sample",
        pos=20.0,
        volume_label=volume_labels,
        subjects_dir=subjects_dir,
        add_interpolator=False,
    )
    fwd = mne.make_forward_solution(
        evoked.info, fname_trans, src_vol, sphere, mindist=1.0
    )
    nsrc = sum(s["nuse"] for s in src_vol)
    assert fwd["nsource"] == nsrc
    return fwd


@pytest.fixture
def fwd_volume_small(_fwd_subvolume):
    """Provide a small volumetric source space."""
    return _fwd_subvolume.copy()


@pytest.fixture(scope="session")
def _all_src_types_fwd(_fwd_surf, _fwd_subvolume):
    """Create all three forward types (surf, vol, mixed)."""
    fwds = dict(surface=_fwd_surf.copy(), volume=_fwd_subvolume.copy())
    with pytest.raises(RuntimeError, match="Invalid source space with kinds"):
        fwds["volume"]["src"] + fwds["surface"]["src"]

    # mixed (4)
    fwd = fwds["surface"].copy()
    f2 = fwds["volume"].copy()
    del _fwd_surf, _fwd_subvolume
    for keys, axis in [
        (("source_rr",), 0),
        (("source_nn",), 0),
        (("sol", "data"), 1),
        (("_orig_sol",), 1),
    ]:
        a, b = fwd, f2
        key = keys[0]
        if len(keys) > 1:
            a, b = a[key], b[key]
            key = keys[1]
        a[key] = np.concatenate([a[key], b[key]], axis=axis)
    fwd["sol"]["ncol"] = fwd["sol"]["data"].shape[1]
    fwd["nsource"] = fwd["sol"]["ncol"] // 3
    fwd["src"] = fwd["src"] + f2["src"]
    fwds["mixed"] = fwd

    return fwds


@pytest.fixture(scope="session")
def _all_src_types_inv_evoked(_evoked_cov_sphere, _all_src_types_fwd):
    """Compute inverses for all source types."""
    evoked, cov, _ = _evoked_cov_sphere
    invs = dict()
    for kind, fwd in _all_src_types_fwd.items():
        assert fwd["src"].kind == kind
        with pytest.warns(RuntimeWarning, match="has been reduced"):
            invs[kind] = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, cov)
    return invs, evoked


@pytest.fixture(scope="function")
def all_src_types_inv_evoked(_all_src_types_inv_evoked):
    """All source types of inverses, allowing for possible modification."""
    invs, evoked = _all_src_types_inv_evoked
    invs = {key: val.copy() for key, val in invs.items()}
    evoked = evoked.copy()
    return invs, evoked


@pytest.fixture(scope="function")
def mixed_fwd_cov_evoked(_evoked_cov_sphere, _all_src_types_fwd):
    """Compute inverses for all source types."""
    evoked, cov, _ = _evoked_cov_sphere
    return _all_src_types_fwd["mixed"].copy(), cov.copy(), evoked.copy()


@pytest.fixture(scope="session")
def src_volume_labels():
    """Create a 7mm source space with labels."""
    pytest.importorskip("nibabel")
    volume_labels = mne.get_volume_labels_from_aseg(fname_aseg)
    with (
        _record_warnings(),
        pytest.warns(RuntimeWarning, match="Found no usable.*t-vessel.*"),
    ):
        src = mne.setup_volume_source_space(
            "sample",
            7.0,
            mri="aseg.mgz",
            volume_label=volume_labels,
            add_interpolator=False,
            bem=fname_bem,
            subjects_dir=subjects_dir,
        )
    lut, _ = mne.read_freesurfer_lut()
    assert len(volume_labels) == 46
    assert volume_labels[0] == "Unknown"
    assert lut["Unknown"] == 0  # it will be excluded during label gen
    return src, tuple(volume_labels), lut


def _fail(*args, **kwargs):
    __tracebackhide__ = True
    raise AssertionError("Test should not download")


@pytest.fixture(scope="function")
def download_is_error(monkeypatch):
    """Prevent downloading by raising an error when it's attempted."""
    import pooch

    monkeypatch.setattr(pooch, "retrieve", _fail)
    yield


@pytest.fixture()
def fake_retrieve(monkeypatch, download_is_error):
    """Monkeypatch pooch.retrieve to avoid downloading (just touch files)."""
    import pooch

    my_func = _FakeFetch()
    monkeypatch.setattr(pooch, "retrieve", my_func)
    monkeypatch.setattr(pooch, "create", my_func)
    yield my_func


class _FakeFetch:
    def __init__(self):
        self.call_args_list = list()

    @property
    def call_count(self):
        return len(self.call_args_list)

    # Wrapper for pooch.retrieve(...) and pooch.create(...)
    def __call__(self, *args, **kwargs):
        assert "path" in kwargs
        if "fname" in kwargs:  # pooch.retrieve(...)
            self.call_args_list.append((args, kwargs))
            path = Path(kwargs["path"], kwargs["fname"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test")
            return path
        else:  # pooch.create(...) has been called
            self.path = kwargs["path"]
            return self

    # Wrappers for Pooch instances (e.g., in eegbci we pooch.create)
    def fetch(self, fname):
        self(path=self.path, fname=fname)

    def load_registry(self, registry):
        assert Path(registry).exists(), registry


# We can't use monkeypatch because its scope (function-level) conflicts with
# the requests fixture (module-level), so we live with a module-scoped version
# that uses mock
@pytest.fixture(scope="module")
def options_3d():
    """Disable advanced 3d rendering."""
    with mock.patch.dict(
        os.environ,
        {
            "MNE_3D_OPTION_ANTIALIAS": "false",
            "MNE_3D_OPTION_DEPTH_PEELING": "false",
            "MNE_3D_OPTION_SMOOTH_SHADING": "false",
            "MNE_3D_OPTION_SSAO": "false",
            "MNE_3D_OPTION_THEME": "light",  # unify colors across setups
        },
    ):
        yield


@pytest.fixture(scope="session", autouse=True)
def protect_config():
    """Protect ~/.mne."""
    temp = _TempDir()
    with mock.patch.dict(os.environ, {"_MNE_FAKE_HOME_DIR": temp}):
        yield


def _test_passed(request):
    if _phase_report_key not in request.node.stash:
        return True
    report = request.node.stash[_phase_report_key]
    return "call" in report and report["call"].outcome == "passed"


@pytest.fixture()
def brain_gc(request):
    """Ensure that brain can be properly garbage collected."""
    keys = (
        "renderer_interactive",
        "renderer_interactive_pyvistaqt",
        "renderer",
        "renderer_pyvistaqt",
        "renderer_notebook",
        "renderer_offscreen",
    )
    assert set(request.fixturenames) & set(keys) != set()
    for key in keys:
        if key in request.fixturenames:
            backend_name = request.getfixturevalue(key)._get_3d_backend()
            close_func = request.getfixturevalue(key).backend._close_all
            break
    if backend_name not in ("pyvistaqt", "offscreen"):
        yield
        return
    from mne.viz import Brain

    # a failed test's traceback keeps its Brain alive, so only blame this test's
    brains_before = weakref.WeakSet(Brain._instances)
    # Snapshot pins nothing alive, so VTK objects that pre-date the test (e.g.
    # held by module-level state) are never reported. freeze=True moves the live
    # heap into the permanent generation instead of recording ids
    snap = Snapshot(_is_vtk, label="VTK", freeze=True)
    try:
        yield
        close_func()
        if backend_name == "pyvistaqt":
            # pyvistaqt >= 0.11.3 schedules the plotter's window for deferred
            # deletion (deleteLater) on close; until Qt processes it, the C++ window
            # object keeps its Python wrapper (and thereby the whole plotter graph)
            # alive.
            from qtpy.QtCore import QEvent
            from qtpy.QtWidgets import QApplication

            app = QApplication.instance()
            if app is not None:
                for _ in range(2):
                    app.processEvents()
                    app.sendPostedEvents(None, QEvent.DeferredDelete)
        if not _test_passed(request):
            return
        # The collect must happen *before* list(Brain._instances) is evaluated:
        # a Brain in a dead reference cycle is still in the WeakSet until
        # collected, and the list would pin it alive and falsely report it.
        gc_collect_once(request)
        # VTK objects aren't individually tracked, so this is the check the
        # freeze exists for. It has to run before the Brain check, because it is
        # what thaws: a referrer chain built on a frozen heap cannot see any of
        # the containers that pre-date the freeze.
        snap.assert_no_new("after", request=request)
        # Brain._instances is a WeakSet populated only when MNE_3D_BACKEND_TESTING
        # is set (see Brain.__init__), so use it instead of a slow gc.get_objects()
        # scan of the whole process to check for lingering Brain instances.
        assert_no_instances(
            Brain,
            "after",
            request=request,
            objs=[b for b in Brain._instances if b not in brains_before],
        )
    finally:
        snap.thaw()  # no-op once assert_no_new() has thawed


@pytest.fixture()
def mpl_gc(request):
    """Ensure that matplotlib figures can be properly garbage collected."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    # GUI backends (e.g., for interactive debugging) can keep figures alive themselves
    if plt.get_backend().lower() != "agg":
        yield
        return

    from mne.viz.topomap import _no_op_axes
    from mne.viz.ui_events import _cleanup_agg

    _no_op_axes()  # cached on first use, so its figure is meant to stay alive
    snap = Snapshot(Figure, label="matplotlib", freeze=True)  # see brain_gc
    try:
        yield
        # Only clean up after figures that were left open: the code under test is
        # responsible for the ones that it closed
        for num in plt.get_fignums():
            fig = plt.figure(num)
            plt.close(fig)
            _cleanup_agg(fig)
            del fig
        if _test_passed(request):
            # assert_no_new collects once, but figures with blitted widgets need two:
            # freeing the widget runs a finalizer that then releases the canvas
            gc.collect()
            snap.assert_no_new("after", request=request)
    finally:
        snap.thaw()


_files = list()
# Per-nodeid total duration (setup + call + teardown) and whether any phase was an
# unexpected skip. Accumulated in pytest_runtest_logreport because under pytest-xdist
# the tests run in worker processes, and xdist replays every TestReport through
# pytest_runtest_logreport on the controller
_durations: dict[str, float] = defaultdict(float)
_bad_skips: set[str] = set()


def pytest_runtest_logreport(report: pytest.TestReport):
    """Accumulate per-test durations and unexpected skips."""
    _durations[report.nodeid] += report.duration
    if (
        report.outcome in ("error", "failed")
        and "UNEXPECTED SKIP" in report.longreprtext
    ):
        _bad_skips.add(report.nodeid)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int):
    """Handle the end of the session."""
    if exitstatus == pytest.ExitCode.OK and _bad_skips:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    n = session.config.option.durations
    if n is None:
        return
    print("\n")
    # get the number to print
    files = defaultdict(lambda: 0.0)
    for nodeid, dur in _durations.items():
        parts = Path(nodeid.split(":")[0]).parts
        # split mne/tests/test_whatever.py into separate categories since these
        # are essentially submodule-level tests. Keeping just [:3] works,
        # except for mne/viz where we want level-4 granulatity
        split_submodules = (("mne", "viz"), ("mne", "preprocessing"))
        parts = parts[: 4 if parts[:2] in split_submodules else 3]
        if not parts[-1].endswith(".py"):
            parts = parts + ("",)
        file_key = "/".join(parts)
        files[file_key] += dur
    files = sorted(list(files.items()), key=lambda x: x[1])[::-1]
    # print
    _files[:] = files[:n]


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Print the module-level timings."""
    writer = terminalreporter
    n = len(_files)
    if n:
        writer.line("")  # newline
        writer.write_sep("=", f"slowest {n} test module{_pl(n)}")
        names, timings = zip(*_files)
        timings = [f"{timing:0.2f}s total" for timing in timings]
        rjust = max(len(timing) for timing in timings)
        timings = [timing.rjust(rjust) for timing in timings]
        for name, timing in zip(names, timings):
            writer.line(f"{timing.ljust(15)}{name}")


def pytest_report_header(config, startdir=None) -> list[str]:
    """Add information to the pytest run header."""
    out = [f"MNE {mne.__version__} -- {Path(mne.__file__).parent}"]
    if MNE_TEST_ALLOW_SKIP is not None:
        out += [f"    Allowed skips: {MNE_TEST_ALLOW_SKIP!r}"]
    return out


@pytest.fixture(scope="function", params=("Numba", "NumPy"))
def numba_conditional(monkeypatch, request):
    """Test both code paths on machines that have Numba."""
    assert request.param in ("Numba", "NumPy")
    if request.param == "NumPy" and has_numba:
        monkeypatch.setattr(numerics, "_arange_div", numerics._arange_div_fallback)
    if request.param == "Numba" and not has_numba:
        pytest.skip("Numba not installed")
    yield request.param


# Create one nbclient and reuse it
@pytest.fixture(scope="session")
def _nbclient():
    try:
        import jupyter  # noqa
        import nbformat
        import nest_asyncio2  # noqa
        import trame  # noqa
        from ipywidgets import Button  # noqa
        from jupyter_client import AsyncKernelManager
        from nbclient import NotebookClient
    except Exception as exc:
        return pytest.skip(f"Skipping Notebook test: {exc}")
    km = AsyncKernelManager(config=None)
    nb = nbformat.reads(
        """
{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata":{},
   "outputs": [],
   "source":[]
  }
 ],
 "metadata": {
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version":3},
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.7.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}""",
        as_version=4,
    )
    client = NotebookClient(nb, km=km)
    yield client
    try:
        client._cleanup_kernel()
    except Exception:
        pass


@pytest.fixture(scope="function")
def nbexec(_nbclient):
    """Execute Python code in a notebook."""
    # Adapted/simplified from nbclient/client.py (BSD-3-Clause)
    from nbclient.exceptions import CellExecutionError

    _nbclient._cleanup_kernel()

    def execute(code, reset=False):
        _nbclient.reset_execution_trackers()
        with _nbclient.setup_kernel():
            assert _nbclient.kc is not None
            cell = Bunch(cell_type="code", metadata={}, source=dedent(code), outputs=[])
            try:
                _nbclient.execute_cell(cell, 0, execution_count=0)
            except CellExecutionError:  # pragma: no cover
                for kind in ("stdout", "stderr"):
                    print(
                        "\n".join(
                            o["text"] for o in cell.outputs if o.get("name", "") == kind
                        ),
                        file=getattr(sys, kind),
                    )
                raise
            _nbclient.set_widgets_metadata()

    yield execute


def pytest_runtest_call(item):
    """Run notebook code written in Python."""
    if "nbexec" in getattr(item, "fixturenames", ()):
        nbexec = item.funcargs["nbexec"]
        code = inspect.getsource(getattr(item.module, item.name.split("[")[0]))
        code = code.splitlines()
        ci = 0
        for ci, c in enumerate(code):
            if c.startswith("    "):  # actual content
                break
        code = "\n".join(code[ci:])

        def run(nbexec=nbexec, code=code):
            nbexec(code)

        item.runtest = run
    return


@pytest.fixture(
    params=(
        [nirsport2, nirsport2_snirf, testing._pytest_param()],
        [nirsport2_2021_9, nirsport2_20219_snirf, testing._pytest_param()],
    )
)
def nirx_snirf(request):
    """Return a (raw_nirx, raw_snirf) matched pair."""
    pytest.importorskip("h5py")
    skipper = request.param[2].marks[0].mark
    if skipper.args[0]:  # will skip
        pytest.skip(skipper.kwargs["reason"])
    return (
        read_raw_nirx(request.param[0], preload=True),
        read_raw_snirf(request.param[1], preload=True),
    )


@pytest.fixture
def qt_windows_closed(request, qapp):
    """Ensure that no new Qt windows are open after a test."""
    _check_skip_backend("pyvistaqt")
    from qtpy.QtCore import QEvent

    # pyvistaqt >= 0.11.3 deletes plotter windows via deleteLater on close;
    # processEvents alone never dispatches those DeferredDelete events, so
    # drain them symmetrically before counting and before re-counting (a
    # pending deletion from an earlier test must not inflate n_before)
    for _ in range(2):
        qapp.processEvents()
        qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()
    n_before = len(qapp.topLevelWidgets())
    yield
    for _ in range(2):
        qapp.processEvents()
        qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()
    # Don't check when the test fails
    if not _test_passed(request):
        return
    widgets = qapp.topLevelWidgets()
    n_after = len(widgets)
    assert n_before == n_after, widgets[-4:]


# https://docs.pytest.org/en/latest/example/simple.html#making-test-result-information-available-in-fixtures  # noqa: E501
_phase_report_key = StashKey()


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Stash the status of each item."""
    outcome = yield
    rep: pytest.TestReport = outcome.get_result()
    item.stash.setdefault(_phase_report_key, {})[rep.when] = rep


def pytest_report_teststatus(
    report: pytest.TestReport | pytest.CollectReport,
    config: pytest.Config,
):
    """Turn unexpected skips into errors."""
    if report.outcome == "skipped":
        return _modify_report_skips(report)
    # already converted, e.g., in an xdist worker before the report was sent here
    if report.outcome in ("error", "failed") and "UNEXPECTED SKIP" in str(
        report.longrepr
    ):
        return report.outcome, report.outcome[0].upper(), "UNEXPECTED SKIP"


# Default means "allow all skips". Can use something like "$." to mean
# "never match", i.e., "treat all skips as errors"
MNE_TEST_ALLOW_SKIP = os.getenv("MNE_TEST_ALLOW_SKIP", None)
_valid_skips_re = re.compile(MNE_TEST_ALLOW_SKIP or ".*", re.DOTALL | re.IGNORECASE)


# To turn unexpected skips into errors, we need to look both at the collection phase
# (for decorated tests) and the call phase (for things like `importorskip`
# within the test body). code adapted from pytest-error-for-skips
def _modify_report_skips(report: pytest.TestReport | pytest.CollectReport):
    if not report.skipped and report.outcome != "skipped":
        return
    if MNE_TEST_ALLOW_SKIP is None:
        return
    assert isinstance(report, pytest.TestReport | pytest.CollectReport), type(report)
    if isinstance(report.longrepr, tuple):
        file, lineno, reason = report.longrepr
    else:
        file, lineno, reason = "<unknown>", 1, str(report.longrepr)
    if _valid_skips_re.match(reason):
        return
    if file.endswith("doctest.py"):  # _python/doctest.py
        return
    # xfail tests (marked or imperative) aren't true "skips" but show up as skipped
    if hasattr(report, "wasxfail"):
        return
    if reason.startswith("Skipped: "):
        reason = reason[9:]
    report.longrepr = f"{file}:{lineno}: UNEXPECTED SKIP: {reason!r}"
    # Make it show up as an error in the report
    report.outcome = "error" if isinstance(report, pytest.TestReport) else "failed"
    return report.outcome, report.outcome[0].upper(), "UNEXPECTED SKIP"


@pytest.fixture(scope="function")
def eyetrack_cal():
    """Create a toy calibration instance."""
    screen_size = (0.4, 0.225)  # width, height in meters
    screen_resolution = (1920, 1080)
    screen_distance = 0.7  # meters
    onset = 0
    model = "HV9"
    eye = "R"
    avg_error = 0.5
    max_error = 1.0
    positions = np.zeros((9, 2))
    offsets = np.zeros((9,))
    gaze = np.zeros((9, 2))
    cal = mne.preprocessing.eyetracking.Calibration(
        screen_size=screen_size,
        screen_distance=screen_distance,
        screen_resolution=screen_resolution,
        eye=eye,
        model=model,
        positions=positions,
        offsets=offsets,
        gaze=gaze,
        onset=onset,
        avg_error=avg_error,
        max_error=max_error,
    )
    return cal


@pytest.fixture(scope="function")
def eyetrack_raw():
    """Create a toy raw instance with eyetracking channels."""
    # simulate a steady fixation at the center pixel of a 1920x1080 resolution screen
    shape = (1, 100)  # x or y, time
    data = np.vstack([np.full(shape, 960), np.full(shape, 540), np.full(shape, 0)])

    info = info = mne.create_info(
        ch_names=["xpos", "ypos", "pupil"], sfreq=100, ch_types="eyegaze"
    )
    more_info = dict(
        xpos=("eyegaze", "px", "right", "x"),
        ypos=("eyegaze", "px", "right", "y"),
        pupil=("pupil", "au", "right"),
    )
    raw = mne.io.RawArray(data, info)
    raw = mne.preprocessing.eyetracking.set_channel_types_eyetrack(raw, more_info)
    return raw
