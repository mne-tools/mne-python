# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.


import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal, assert_raises

from mne import create_info
from mne._fiff._digitization import _get_dig_eeg, _get_fid_coords
from mne._fiff.constants import FIFF
from mne.channels import compute_native_head_t, make_standard_montage
from mne.channels.montage import HEAD_SIZE_DEFAULT, get_builtin_montages
from mne.io import RawArray
from mne.preprocessing.nirs import beer_lambert_law, optical_density
from mne.transforms import _angle_between_quats, _get_trans, rot_to_quat


@pytest.mark.parametrize("kind", get_builtin_montages())
def test_standard_montages_have_fids(kind):
    """Test standard montage are all in unknown coord (have fids)."""
    montage = make_standard_montage(kind)
    fids, coord_frame = _get_fid_coords(montage.dig)
    for k, v in fids.items():
        assert v is not None, k
    for d in montage.dig:
        if kind.startswith(("artinis", "colin27", "mgh")):
            want = FIFF.FIFFV_COORD_MRI
        else:
            want = FIFF.FIFFV_COORD_UNKNOWN
        assert d["coord_frame"] == want


def test_standard_montage_errors():
    """Test error handling for wrong keys."""
    _msg = "Invalid value for the 'kind' parameter..*but got.*not-here"
    with pytest.raises(ValueError, match=_msg):
        _ = make_standard_montage("not-here")
    with pytest.raises(ValueError, match="but got.*standard_1005"):
        _ = make_standard_montage("standard_1005")
        # renamed montages point to their new names
    with pytest.raises(ValueError, match="renamed to 'colin27_1020'"):
        _ = make_standard_montage("standard_1020")
    info = create_info(["Cz"], 1000.0, "eeg")
    with pytest.raises(ValueError, match="renamed to 'colin27_1005'"):
        info.set_montage("standard_1005")


@pytest.mark.parametrize("head_size", (HEAD_SIZE_DEFAULT, 0.05))
@pytest.mark.parametrize(
    "kind, tol",
    [
        ["EGI_256", 1e-5],
        ["easycap-M1", 1e-8],
        ["easycap-M10", 1e-8],
        ["biosemi128", 1e-8],
        ["biosemi16", 1e-8],
        ["biosemi160", 1e-8],
        ["biosemi256", 1e-8],
        ["biosemi32", 1e-8],
        ["biosemi64", 1e-8],
        ["brainproducts-RNP-BA-128", 1e-8],
        ["spherical_1005", 1e-4],
        ["spherical_1010", 1e-4],
        ["spherical_1020", 1e-4],
    ],
)
def test_standard_montages_on_sphere(kind, tol, head_size):
    """Test some standard montage are on sphere."""
    kwargs = dict()
    if head_size != HEAD_SIZE_DEFAULT:
        kwargs["head_size"] = head_size
    montage = make_standard_montage(kind, **kwargs)
    eeg_loc = np.array([ch["r"] for ch in _get_dig_eeg(montage.dig)])

    assert_allclose(
        actual=np.linalg.norm(eeg_loc, axis=1),
        desired=np.full((eeg_loc.shape[0],), head_size),
        atol=tol,
    )


def test_standard_superset():
    """Test some properties that should hold for superset montages."""
    # new montages, tweaked to end up at the same size as the others
    m_1005 = make_standard_montage("colin27_1005", 0.0970)
    m_1020 = make_standard_montage("colin27_1020", 0.0991)
    assert len(set(m_1005.ch_names) - set(m_1020.ch_names)) > 0
    # XXX weird that this is not a proper superset...
    assert set(m_1020.ch_names) - set(m_1005.ch_names) == {"O10", "O9"}
    c_1005 = m_1005._get_ch_pos()
    for key, value in m_1020._get_ch_pos().items():
        if key not in ("O10", "O9"):
            assert_allclose(c_1005[key], value, atol=1e-4, err_msg=key)


def test_spherical_montages_superset():
    """Test superset relations and position consistency for spherical montages."""
    m_1005 = make_standard_montage("spherical_1005")
    m_1010 = make_standard_montage("spherical_1010")
    m_1020 = make_standard_montage("spherical_1020")

    # strict superset chain (1005 ⊃ 1010 ⊃ 1020)
    assert set(m_1010.ch_names) < set(m_1005.ch_names)
    assert set(m_1020.ch_names) < set(m_1010.ch_names)
    # common 10-10 caps are covered
    m_biosemi = make_standard_montage("biosemi64")
    assert set(m_biosemi.ch_names) < set(m_1010.ch_names)

    # shared channel positions are consistent across the chain
    p_1005 = m_1005._get_ch_pos()
    p_1010 = m_1010._get_ch_pos()
    p_1020 = m_1020._get_ch_pos()
    for key in p_1010:
        assert_allclose(p_1005[key], p_1010[key], atol=1e-5, err_msg=key)
    for key in p_1020:
        assert_allclose(p_1010[key], p_1020[key], atol=1e-5, err_msg=key)

    # fiducials are at the canonical head-frame cardinal directions
    from mne._fiff._digitization import _get_fid_coords

    fids, _ = _get_fid_coords(m_1005.dig)
    head_size = HEAD_SIZE_DEFAULT
    assert_allclose(fids["nasion"], [0, head_size, 0], atol=1e-4)
    assert_allclose(fids["lpa"], [-head_size, 0, 0], atol=1e-4)
    assert_allclose(fids["rpa"], [head_size, 0, 0], atol=1e-4)


def _simulate_artinis_octamon():
    """Simulate artinis OctaMon channel data from numpy data.

    This is to test data that is imported with missing or incorrect montage
    info. This data can then be used to test the set_montage function.
    """
    rng = np.random.default_rng(42)
    data = np.absolute(rng.normal(size=(16, 100)))
    ch_names = [
        "S1_D1 760",
        "S1_D1 850",
        "S2_D1 760",
        "S2_D1 850",
        "S3_D1 760",
        "S3_D1 850",
        "S4_D1 760",
        "S4_D1 850",
        "S5_D2 760",
        "S5_D2 850",
        "S6_D2 760",
        "S6_D2 850",
        "S7_D2 760",
        "S7_D2 850",
        "S8_D2 760",
        "S8_D2 850",
    ]
    ch_types = ["fnirs_cw_amplitude" for _ in ch_names]
    sfreq = 10.0  # Hz
    info = create_info(ch_names=ch_names, ch_types=ch_types, sfreq=sfreq)
    for i, ch_name in enumerate(ch_names):
        info["chs"][i]["loc"][9] = int(ch_name.split(" ")[1])
    raw = RawArray(data, info)

    return raw


def _simulate_artinis_brite23():
    """Simulate artinis Brite23 channel data from numpy data.

    This is to test data that is imported with missing or incorrect montage
    info. This data can then be used to test the set_montage function.
    """
    rng = np.random.default_rng(0)
    data = rng.normal(size=(46, 100))
    sd_names = [
        "S1_D1",
        "S2_D1",
        "S3_D1",
        "S4_D1",
        "S3_D2",
        "S4_D2",
        "S5_D2",
        "S4_D3",
        "S5_D3",
        "S6_D3",
        "S5_D4",
        "S6_D4",
        "S7_D4",
        "S6_D5",
        "S7_D5",
        "S8_D5",
        "S7_D6",
        "S8_D6",
        "S9_D6",
        "S8_D7",
        "S9_D7",
        "S10_D7",
        "S11_D7",
    ]
    ch_names = []
    ch_types = []
    for name in sd_names:
        ch_names.append(name + " hbo")
        ch_types.append("hbo")
        ch_names.append(name + " hbr")
        ch_types.append("hbr")
    sfreq = 10.0  # Hz
    info = create_info(ch_names=ch_names, ch_types=ch_types, sfreq=sfreq)
    raw = RawArray(data, info)

    return raw


@pytest.mark.parametrize("kind", ("octamon", "brite23"))
def test_set_montage_artinis_fsaverage(kind):
    """Test that artinis montages match fsaverage's head<->MRI transform."""
    # Compare OctaMon and Brite23 to fsaverage
    trans_fs, _ = _get_trans("fsaverage")
    montage = make_standard_montage(f"artinis-{kind}")
    trans = compute_native_head_t(montage)
    assert trans["to"] == trans_fs["to"]
    assert trans["from"] == trans_fs["from"]
    translation = 1000 * np.linalg.norm(
        trans["trans"][:3, 3] - trans_fs["trans"][:3, 3]
    )
    assert 0 < translation < 1  # mm
    rotation = np.rad2deg(
        _angle_between_quats(
            rot_to_quat(trans["trans"][:3, :3]), rot_to_quat(trans_fs["trans"][:3, :3])
        )
    )
    assert 0 < rotation < 1  # degrees


def test_set_montage_artinis_basic():
    """Test that OctaMon and Brite23 montages are set properly."""
    # Test OctaMon montage
    montage_octamon = make_standard_montage("artinis-octamon")
    montage_brite23 = make_standard_montage("artinis-brite23")
    raw = _simulate_artinis_octamon()
    raw_od = optical_density(raw)
    old_info = raw.info.copy()
    old_info_od = raw_od.info.copy()
    raw.set_montage(montage_octamon)
    raw_od.set_montage(montage_octamon)
    raw_hb = beer_lambert_law(raw_od, ppf=6)  # montage needed for BLL
    # Check that the montage was actually modified
    assert_raises(
        AssertionError,
        assert_array_almost_equal,
        old_info["chs"][0]["loc"][:9],
        raw.info["chs"][0]["loc"][:9],
    )
    assert_raises(
        AssertionError,
        assert_array_almost_equal,
        old_info_od["chs"][0]["loc"][:9],
        raw_od.info["chs"][0]["loc"][:9],
    )

    # Check a known location
    assert_array_almost_equal(
        raw.info["chs"][0]["loc"][:3], [0.054243, 0.081884, 0.054544]
    )
    assert_array_almost_equal(
        raw.info["chs"][8]["loc"][:3], [-0.03013, 0.105097, 0.055894]
    )
    assert_array_almost_equal(
        raw.info["chs"][12]["loc"][:3], [-0.055681, 0.086566, 0.055858]
    )
    assert_array_almost_equal(
        raw_od.info["chs"][12]["loc"][:3], [-0.055681, 0.086566, 0.055858]
    )
    assert_array_almost_equal(
        raw_hb.info["chs"][12]["loc"][:3], [-0.055681, 0.086566, 0.055858]
    )
    # Check that locations are identical for a pair of channels (all elements
    # except the 10th which is the wavelength if not hbo and hbr type)
    assert_array_almost_equal(
        raw.info["chs"][0]["loc"][:9], raw.info["chs"][1]["loc"][:9]
    )
    assert_array_almost_equal(
        raw_od.info["chs"][0]["loc"][:9], raw_od.info["chs"][1]["loc"][:9]
    )
    assert_array_almost_equal(
        raw_hb.info["chs"][0]["loc"][:9], raw_hb.info["chs"][1]["loc"][:9]
    )

    # Test Brite23 montage
    raw = _simulate_artinis_brite23()
    old_info = raw.info.copy()
    raw.set_montage(montage_brite23)
    # Check that the montage was actually modified
    assert_raises(
        AssertionError,
        assert_array_almost_equal,
        old_info["chs"][0]["loc"][:9],
        raw.info["chs"][0]["loc"][:9],
    )
    # Check a known location
    assert_array_almost_equal(
        raw.info["chs"][0]["loc"][:3], [0.068931, 0.046201, 0.072055]
    )
    assert_array_almost_equal(
        raw.info["chs"][8]["loc"][:3], [0.055196, 0.082757, 0.052165]
    )
    assert_array_almost_equal(
        raw.info["chs"][12]["loc"][:3], [0.033592, 0.102607, 0.047423]
    )
    # Check that locations are identical for a pair of channels (all elements
    # except the 10th which is the wavelength if not hbo and hbr type)
    assert_array_almost_equal(
        raw.info["chs"][0]["loc"][:9], raw.info["chs"][1]["loc"][:9]
    )

    # Test channel variations
    raw_old = _simulate_artinis_brite23()
    # Raw missing some channels that are in the montage: pass
    raw = raw_old.copy()
    raw.pick(["S1_D1 hbo", "S1_D1 hbr"])
    raw.set_montage("artinis-brite23")

    # Unconventional channel pair: pass
    raw = raw_old.copy()
    info_new = create_info(
        ["S11_D1 hbo", "S11_D1 hbr"], raw.info["sfreq"], ["hbo", "hbr"]
    )
    rng = np.random.default_rng(0)
    new = RawArray(rng.normal(size=(2, len(raw))), info_new)
    raw.add_channels([new], force_update_info=True)
    raw.set_montage("artinis-brite23")

    # Source not in montage: fail
    raw = raw_old.copy()
    info_new = create_info(
        ["S12_D7 hbo", "S12_D7 hbr"], raw.info["sfreq"], ["hbo", "hbr"]
    )
    new = RawArray(rng.normal(size=(2, len(raw))), info_new)
    raw.add_channels([new], force_update_info=True)
    with pytest.raises(ValueError, match="not in list"):
        raw.set_montage("artinis-brite23")

    # Detector not in montage: fail
    raw = raw_old.copy()
    info_new = create_info(
        ["S11_D8 hbo", "S11_D8 hbr"], raw.info["sfreq"], ["hbo", "hbr"]
    )
    new = RawArray(rng.normal(size=(2, len(raw))), info_new)
    raw.add_channels([new], force_update_info=True)
    with pytest.raises(ValueError, match="not in list"):
        raw.set_montage("artinis-brite23")
