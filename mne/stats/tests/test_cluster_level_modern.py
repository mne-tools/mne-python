# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

from functools import partial
from unittest import mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal, assert_array_equal

from mne import EpochsArray, EvokedArray, combine_evoked, create_info
from mne.channels import find_ch_adjacency
from mne.stats import (
    cluster_test,
    combine_adjacency,
    f_mway_rm,
    f_oneway,
    f_threshold_mway_rm,
    permutation_cluster_1samp_test,
    permutation_cluster_test,
    ttest_1samp_no_p,
)
from mne.stats.cluster_level import ClusterResult, _rm_anova_stat_fun
from mne.time_frequency import AverageTFRArray, BaseTFR, EpochsTFRArray
from mne.utils import GetEpochsMixin

pd = pytest.importorskip("pandas")
pytest.importorskip("formulaic")  # required for cluster_test API


def _convert_cluster_slices_to_arrays(clusters, stat_obs_shape):
    """Old API sometimes returns slices, we always want masked arrays."""
    cluster_masks = list()
    for clust in clusters:
        clust_mask = np.zeros(stat_obs_shape, bool)
        clust_mask[clust] = True
        cluster_masks.append(clust_mask)
    return cluster_masks


def test_cluster_test_one_sample(stat_conditions):
    """Test cluster_test with a single-group (1-sample) design."""
    condition1_1d, _, _, _ = stat_conditions
    df = pd.DataFrame(dict(data=[condition1_1d], group=["only"]))
    kwargs = dict(n_permutations=100, tail=0, rng=1, buffer_size=None)
    T_obs, clusters, cluster_pvals, H0 = permutation_cluster_1samp_test(
        condition1_1d, **kwargs
    )
    result = cluster_test(df, "data ~ group", **kwargs)
    assert result.stat_name == "paired T-statistic"
    assert result.n_permutations == len(result.H0)
    assert_array_equal(result.H0, H0)
    assert_array_equal(result.stat_obs, T_obs)
    assert_array_equal(result.cluster_p_values, cluster_pvals)
    assert len(result.clusters) == len(clusters)
    for clu1, clu2 in zip(result.clusters, clusters):
        assert_array_equal(clu1, clu2)


def test_compare_old_and_new_cluster_api(stat_conditions):
    """Test for same results from old and new APIs."""
    condition1_1d, condition2_1d, condition1_2d, condition2_2d = stat_conditions
    df_1d = pd.DataFrame(
        dict(
            data=[condition1_1d, condition2_1d],
            condition=["a", "b"],
        )
    )
    kwargs = dict(n_permutations=100, tail=1, rng=1, buffer_size=None, out_type="mask")
    F_obs, clusters, cluster_pvals, H0 = permutation_cluster_test(
        [condition1_1d, condition2_1d], **kwargs
    )
    formula = "data ~ condition"
    cluster_result = cluster_test(df_1d, formula, **kwargs)

    for clust in cluster_result.clusters:
        assert clust.shape == cluster_result.stat_obs.shape
    assert_array_equal(cluster_result.H0, H0)
    assert_array_equal(cluster_result.stat_obs, F_obs)
    assert_array_equal(cluster_result.cluster_p_values, cluster_pvals)

    assert len(clusters) == len(cluster_result.clusters)
    # Convert slices to masked arrays
    cluster_masks = _convert_cluster_slices_to_arrays(clusters, F_obs.shape)
    for cluster, res_clust in zip(cluster_masks, cluster_result.clusters):
        # bool_clust = np.zeros(F_obs.shape, bool)
        # bool_clust[cluster] = True
        np.testing.assert_array_equal(cluster.T, res_clust)


@pytest.mark.parametrize(
    "Inst", (EpochsArray, EvokedArray, EpochsTFRArray, AverageTFRArray)
)
@pytest.mark.filterwarnings('ignore:Ignoring argument "tail":RuntimeWarning')
def test_new_cluster_api(Inst):
    """Test handling different MNE objects in the cluster API."""
    rng = np.random.default_rng(seed=8675309)
    is_epo = GetEpochsMixin in Inst.__mro__
    is_tfr = BaseTFR in Inst.__mro__

    ch_names = ["Fz", "Cz", "Pz", "C3", "C4"]  # spread out, so Delaunay works
    n_epo, n_chan, n_freq, n_times = 6, len(ch_names), 4, 5

    # prepare the dimensions of the simulated data, then simulate
    size = (n_chan,)
    if is_epo:
        size = (n_epo, *size)
    if is_tfr:
        size = (*size, n_freq)
    size = (*size, n_times)
    data = rng.normal(size=size)

    # construct the instance
    info = create_info(ch_names=ch_names, sfreq=1000, ch_types="eeg")
    info.set_montage("spherical_1020")
    kw = dict(times=np.arange(n_times), freqs=np.arange(n_freq)) if is_tfr else dict()
    cond_a = Inst(data=data, info=info, **kw)
    cond_b = cond_a.copy()
    # introduce a significant difference in a specific region, time, and frequency
    ch_start, ch_end = 0, 2  # 2 channels
    t_start, t_end = 2, 4  # 2 times
    f_start, f_end = 2, 4  # 2 freqs
    if is_tfr:
        cond_b._data[..., ch_start:ch_end, f_start:f_end, t_start:t_end] += 2
    else:
        cond_b._data[..., ch_start:ch_end, t_start:t_end] += 2
    # for Evokeds/AverageTFRs, we create fake "subjects" as our observations within each
    # condition. We add a bit of noise while we do so.
    if not is_epo:
        insts = list()
        for cond in cond_a, cond_b:
            for _n in range(n_epo):
                if not _n:
                    insts.append(cond)
                    continue
                _cond = cond.copy()
                _cond.data += rng.normal(scale=0.1, size=_cond.data.shape)
                insts.append(_cond)
        conds = np.repeat(["a", "b"], n_epo).tolist()
    else:
        # For Epochs(TFR)Array, each epoch is an observation and they're already
        # noisy/non-identical, so no duplication / noise-addition necessary.
        insts = [cond_a, cond_b]
        conds = ["a", "b"]

    # run new clustering API
    df = pd.DataFrame(dict(data=insts, condition=conds))
    kwargs = dict(n_permutations=100, rng=42, tail=1, buffer_size=None, out_type="mask")
    result_new_api = cluster_test(df, "data~condition", **kwargs)
    # make sure channels are last dimension for old API
    if is_epo:
        assert result_new_api.stat_obs.shape == df["data"][0].get_data()[0, ...].shape
        axes = (0, 3, 2, 1) if is_tfr else (0, 2, 1)
        X = [cond_a.get_data().transpose(*axes), cond_b.get_data().transpose(*axes)]
    else:
        assert result_new_api.stat_obs.shape == df["data"][0].get_data().shape
        axes = (2, 1, 0) if is_tfr else (1, 0)
        Xa = list()
        Xb = list()
        for inst, cond in zip(insts, conds):
            container = Xa if cond == "a" else Xb
            container.append(inst.get_data().transpose(*axes))
        X = [np.stack(Xa), np.stack(Xb)]

    # the legacy call gets the matrix `adjacency="auto"` is expected to build:
    # sensor adjacency on the (last) channel dimension, lattice on the rest
    ch_adjacency, _ = find_ch_adjacency(info, ch_type=None)
    lattice_dims = (n_times, n_freq) if is_tfr else (n_times,)
    adjacency = combine_adjacency(*lattice_dims, ch_adjacency)
    F_obs, clusters, cluster_pvals, H0 = permutation_cluster_test(
        X, adjacency=adjacency, **kwargs
    )

    for clust in result_new_api.clusters:
        assert clust.shape == result_new_api.stat_obs.shape

    assert_array_almost_equal(result_new_api.H0, H0)
    assert_array_almost_equal(result_new_api.stat_obs, F_obs.T)
    assert_array_almost_equal(result_new_api.cluster_p_values, cluster_pvals)
    assert len(result_new_api.clusters) == len(clusters)
    for clu1, clu2 in zip(result_new_api.clusters, clusters):
        assert_array_equal(clu1, clu2.T)

    if is_tfr:
        with pytest.raises(ValueError, match=r"\(n_channels, n_times\)"):
            result_new_api.to_data_frame(info, cond_a.times)

    # min_adjacent_channels, for every kind of data. The channels come first in the
    # output, and a cluster can only keep a channel with an adjacent channel in the
    # same cluster at the same time (and frequency).
    res = cluster_test(df, "data~condition", min_adjacent_channels=1, **kwargs)
    neighbors = ch_adjacency.toarray().astype(int)
    np.fill_diagonal(neighbors, 0)
    assert len(res.clusters) > 0
    # the same pruning runs on the permutations, so the null can only shrink
    assert np.all(res.H0 <= result_new_api.H0)
    for clust in res.clusters:
        members = clust.reshape(n_chan, -1)
        assert np.all((neighbors @ members)[members])


@pytest.mark.filterwarnings('ignore:Ignoring argument "tail":RuntimeWarning')
def test_cluster_test_rm_anova():
    """Test the interaction-formula (repeated-measures ANOVA) branch of cluster_test."""
    rng = np.random.default_rng(seed=0)
    n_subjects, n_channels, n_times = 8, 3, 6
    info = create_info(n_channels, sfreq=100.0, ch_types="eeg")
    factor_levels = [2, 2]
    conditions = ["a1b1", "a1b2", "a2b1", "a2b2"]
    data = {
        cond: rng.normal(size=(n_subjects, n_channels, n_times)) for cond in conditions
    }
    # inject an interaction effect (crossover pattern) in the first 2 channels
    data["a1b1"][:, :2] += 3
    data["a2b2"][:, :2] += 3
    data["a1b2"][:, :2] -= 3
    data["a2b1"][:, :2] -= 3

    # reference: old-style call with a hand-rolled f_mway_rm stat_fun, exactly as
    # done in tutorials/stats-sensor-space/70_cluster_rmANOVA_time_freq.py
    def stat_fun(*args):
        return f_mway_rm(
            np.swapaxes(np.asarray(args), 1, 0),
            factor_levels=factor_levels,
            effects="A:B",
            return_pvals=False,
        )[0]

    f_thresh = f_threshold_mway_rm(
        n_subjects, factor_levels, effects="A:B", pvalue=0.001
    )
    # channels last, as required by permutation_cluster_test
    X_old = [data[cond].transpose(0, 2, 1) for cond in conditions]
    kwargs = dict(
        n_permutations=100,
        tail=1,
        rng=3,
        buffer_size=None,
        out_type="indices",
        threshold=f_thresh,
        adjacency=False,  # this info has no montage, so "auto" can't apply
    )
    F_obs, clusters, cluster_pvals, H0 = permutation_cluster_test(
        X_old, stat_fun=stat_fun, **kwargs
    )

    # new API: one row per (subject, condition), with an EvokedArray holding that
    # subject's data for that condition
    rows = list()
    for cond in conditions:
        for subj in range(n_subjects):
            rows.append(
                dict(
                    data=EvokedArray(data[cond][subj], info, tmin=0),
                    modality=cond[1],
                    location=cond[3],
                    subject=subj,
                )
            )
    df = pd.DataFrame(rows)
    result = cluster_test(df, "data ~ modality:location", within_id="subject", **kwargs)

    assert result.stat_name == "F-statistic (repeated-measures ANOVA)"
    assert_array_almost_equal(result.stat_obs, F_obs.T)
    assert len(result.clusters) == len(clusters)
    for clu1, clu2 in zip(result.clusters, clusters):
        assert_array_equal(clu1, tuple(reversed(clu2)))
    # the observed stat and clusters match the legacy API, but the null differs
    # by design: cluster_test permutes repeated-measures data within subject
    # only, whereas the legacy API shuffles rows across the whole design
    assert result.H0.shape == H0.shape
    assert not np.allclose(result.H0, H0)
    assert result.cluster_p_values.shape == cluster_pvals.shape


def test_cluster_test_formula_validation(stat_conditions):
    """Test that cluster_test raises clear errors for unsupported formulas."""
    condition1_1d, condition2_1d, _, _ = stat_conditions
    df = pd.DataFrame(dict(data=[condition1_1d, condition2_1d], a=["x", "y"]))
    df["b"] = "z"

    # multi-term right-hand side ("a+b") is not a single effect
    with pytest.raises(ValueError, match="single term"):
        cluster_test(df, "data ~ a+b")

    # interaction effect requires within_id
    with pytest.raises(ValueError, match="repeated-measures"):
        cluster_test(df, "data ~ a:b")

    # unbalanced repeated-measures design (subject missing an observation)
    rows = [
        dict(data=condition1_1d, a="x", b="p", subject=0),
        dict(data=condition2_1d, a="x", b="q", subject=0),
        dict(data=condition1_1d, a="y", b="p", subject=0),
        # subject 0 is missing the "y"/"q" combination
        dict(data=condition1_1d, a="x", b="p", subject=1),
        dict(data=condition2_1d, a="x", b="q", subject=1),
        dict(data=condition1_1d, a="y", b="p", subject=1),
        dict(data=condition2_1d, a="y", b="q", subject=1),
    ]
    df_unbalanced = pd.DataFrame(rows)
    with pytest.raises(ValueError, match="must have exactly"):
        cluster_test(df_unbalanced, "data ~ a:b", within_id="subject")

    # the dependent variable column must be of one type, and of one shape
    info = create_info(condition1_1d.shape[0], sfreq=10, ch_types="eeg")
    df_types = pd.DataFrame(
        dict(data=[condition1_1d, EvokedArray(condition1_1d, info)], a=["x", "y"])
    )
    with pytest.raises(ValueError, match=r"same type.*\{EvokedArray, ndarray\}"):
        cluster_test(df_types, "data ~ a")
    df_shapes = pd.DataFrame(
        dict(data=[condition1_1d, condition2_1d[:, :-1]], a=["x", "y"])
    )
    with pytest.raises(ValueError, match="consistent shape, but 2 different"):
        cluster_test(df_shapes, "data ~ a")

    with pytest.raises(TypeError, match="df must be an instance of DataFrame"):
        cluster_test(dict(data=[condition1_1d], a=["x"]), "data ~ a")


def test_cluster_test_reduce():
    """Test averaging over extra columns before a paired t-test."""
    # TODO: parametrize this test for Epochs, AveragedTFR etc.
    rng = np.random.default_rng(seed=5)
    n_sub, n_chan, n_times = 6, 3, 8
    info = create_info(n_chan, sfreq=100.0, ch_types="eeg")
    rows = list()
    for si in range(n_sub):
        base = rng.normal(size=(n_chan, n_times))  # per-subject offset
        for cond in ("x", "y"):
            for rep in (1, 2):  # "b" is an extra column, averaged over below
                data = base + rng.normal(scale=0.5, size=(n_chan, n_times))
                if cond == "y":
                    data[:, 3:6] += 2.0
                rows.append(dict(data=EvokedArray(data, info), a=cond, b=rep, c=si))
    df = pd.DataFrame(rows)
    kwargs = dict(within_id="c", adjacency=False, n_permutations=64, rng=0)
    got = cluster_test(df, formula="data ~ a", **kwargs)

    # reducing along "b" must match averaging those replicates by hand
    df_pre = (
        df.groupby(["a", "c"])["data"]
        .agg(lambda evokeds: combine_evoked(evokeds.tolist(), weights="nave"))
        .reset_index()
    )
    want = cluster_test(df_pre, formula="data ~ a", **kwargs)
    assert_array_almost_equal(got.stat_obs, want.stat_obs)
    assert np.isfinite(got.stat_obs).all()


def test_cluster_test_reference():
    """Test that `reference` controls the direction of a paired contrast."""
    rng = np.random.default_rng(seed=42)
    # create data
    n_sub, n_times = 5, 8
    rows = list()
    for si in range(n_sub):
        subj = rng.normal(size=n_times)  # subject offset; makes the data paired
        for cond in ("a", "b"):
            data = subj + rng.normal(scale=0.5, size=n_times)
            if cond == "b":
                data[3:5] += 2  # inject an effect
            rows.append(dict(data=data[np.newaxis], condition=cond, subject=si))
    # add to dataframe
    df = pd.DataFrame(rows)
    kwargs = dict(within_id="subject", tail=0, out_type="mask")

    # by default levels are sorted, and the second one is the reference
    default = cluster_test(df, "data ~ condition", **kwargs)
    assert default.contrast == ("a", "b")
    assert default.reference == "b"
    # only 2 ** (n_sub - 1) distinct sign flips exist, so the exact test runs far
    # fewer permutations than the 1024 requested by default
    assert default.n_permutations == len(default.H0) == 2 ** (n_sub - 1)

    # naming the other level should flip the sign of the statistic
    flipped = cluster_test(df, "data ~ condition", reference="a", **kwargs)
    assert flipped.contrast == ("b", "a")
    assert np.allclose(flipped.stat_obs, -default.stat_obs)

    with pytest.raises(ValueError, match="must be one of the levels"):
        cluster_test(df, "data ~ condition", reference="c", **kwargs)


def test_cluster_test_adjacency():
    """Test that adjacency="auto" uses sensor geometry, not channel order."""
    rng = np.random.default_rng(seed=11)
    ch_names = ["Fz", "Cz", "Pz", "C3", "C4"]
    n_sub, n_chan, n_times = 8, len(ch_names), 10
    info = create_info(ch_names, sfreq=100.0, ch_types="eeg")
    info.set_montage("spherical_1020")

    rows = list()
    for si in range(n_sub):
        base = rng.normal(size=(n_chan, n_times))
        for cond in ("a", "b"):
            data = base + rng.normal(scale=0.5, size=(n_chan, n_times))
            if cond == "b":  # effect on Fz and Cz (neighbors), not on Pz
                data[:2, 3:6] += 2.0
            rows.append(dict(data=EvokedArray(data, info), condition=cond, subject=si))
    df = pd.DataFrame(rows)
    kwargs = dict(within_id="subject", n_permutations=128, rng=0, out_type="mask")

    # "auto" is equivalent to building the same matrix by hand
    ch_adjacency, _ = find_ch_adjacency(info, ch_type=None)
    want = cluster_test(
        df,
        "data ~ condition",
        adjacency=combine_adjacency(n_times, ch_adjacency),
        **kwargs,
    )
    assert_array_equal(ch_adjacency.diagonal(), 1)  # not modified in place
    got = cluster_test(df, "data ~ condition", **kwargs)  # adjacency="auto"
    assert_array_equal(got.stat_obs, want.stat_obs)
    assert_array_equal(got.cluster_p_values, want.cluster_p_values)

    # ... and unlike a lattice over the channel axis, it does not depend on the
    # order the channels happen to appear in
    order = [3, 0, 4, 1, 2]
    df_shuffled = df.copy()
    df_shuffled["data"] = df["data"].map(
        lambda ev: ev.copy().reorder_channels([ch_names[ii] for ii in order])
    )
    shuffled = cluster_test(df_shuffled, "data ~ condition", **kwargs)
    assert_array_equal(shuffled.cluster_p_values, got.cluster_p_values)
    assert_array_equal(shuffled.stat_obs[np.argsort(order)], got.stat_obs)

    with pytest.warns(RuntimeWarning, match="No clusters found"):
        empty = cluster_test(df, "data ~ condition", threshold=1e6, **kwargs)
    assert repr(empty) == "<ClusterResult | 0 clusters, a - b>"
    assert len(empty.clusters) == 0

    # False means every location is its own cluster
    no_adj = cluster_test(df, "data ~ condition", adjacency=False, **kwargs)
    assert len(no_adj.clusters) > len(got.clusters)
    assert all(clust.sum() == 1 for clust in no_adj.clusters)

    # None is no longer accepted, and "auto" needs sensor locations
    with pytest.raises(ValueError, match="adjacency=None is not supported"):
        cluster_test(df, "data ~ condition", adjacency=None, **kwargs)
    with pytest.raises(ValueError, match="Invalid value for the 'adjacency'"):
        cluster_test(df, "data ~ condition", adjacency="lattice", **kwargs)
    df_no_montage = df.copy()
    df_no_montage["data"] = df["data"].map(
        lambda ev: EvokedArray(ev.data, create_info(ch_names, 100.0, "eeg"))
    )
    with pytest.raises(ValueError, match='"auto" could not infer sensor adjacency'):
        cluster_test(df_no_montage, "data ~ condition", **kwargs)
    # min_adjacent_channels needs the sensor adjacency that only "auto" provides
    for adjacency in (False, combine_adjacency(n_times, ch_adjacency)):
        with pytest.raises(ValueError, match='requires adjacency="auto"'):
            cluster_test(
                df,
                "data ~ condition",
                adjacency=adjacency,
                min_adjacent_channels=1,
                **kwargs,
            )
    df_array = df.copy()
    df_array["data"] = df["data"].map(lambda ev: ev.data.T)
    with pytest.raises(ValueError, match="sensor adjacency"):
        cluster_test(df_array, "data ~ condition", min_adjacent_channels=1, **kwargs)
    with pytest.raises(ValueError, match="must be at least 0"):
        cluster_test(df, "data ~ condition", min_adjacent_channels=-1, **kwargs)
    with pytest.raises(TypeError, match="min_adjacent_channels"):
        cluster_test(df, "data ~ condition", min_adjacent_channels=1.5, **kwargs)


@pytest.mark.parametrize("out_type", ("mask", "indices"))
def test_cluster_result_to_data_frame(out_type):
    """Test exporting clusters to a DataFrame."""
    info = create_info(["Fz", "Cz", "Pz", "C3", "C4"], sfreq=100.0, ch_types="eeg")
    info.set_montage("spherical_1020")
    data = np.random.default_rng(seed=0).normal(size=(10, 5, 6))
    data[:, 0, 1:3] += 10  # positive cluster: Fz, then Cz with the peak
    data[:, 1, 2:4] += [10, 50]
    data[:, 2, :2] -= [50, 10]  # negative cluster: Pz
    epochs = EpochsArray(data, info)
    df = pd.DataFrame(dict(data=[epochs], group=["only"]))
    kwargs = dict(n_permutations=10, rng=0, out_type=out_type)

    result = cluster_test(df, "data ~ group", threshold=8, **kwargs)
    table = result.to_data_frame(info, epochs.times)
    stat = result.stat_obs
    want = pd.DataFrame(
        dict(
            p_value=result.cluster_p_values,
            mass=[stat[0, 1:3].sum() + stat[1, 2:4].sum(), stat[2, :2].sum()],
            n_points=[4, 2],
            tmin=[0.01, 0.0],
            tmax=[0.03, 0.01],
            peak_time=[0.03, 0.0],
            peak_channel=["Cz", "Pz"],
            channels=[["Fz", "Cz"], ["Pz"]],
        )
    )
    pd.testing.assert_frame_equal(table, want)

    with pytest.raises(ValueError, match=r"= \(5, 5\)"):
        result.to_data_frame(info, epochs.times[:-1])

    # without clusters: no rows, but the same columns and datatypes
    with pytest.warns(RuntimeWarning, match="No clusters found"):
        empty = cluster_test(df, "data ~ group", threshold=1e6, **kwargs)
    pd.testing.assert_frame_equal(empty.to_data_frame(info, epochs.times), want[:0])


def test_cluster_test_min_adjacent_channels():
    """Test pruning by the minimum number of supra-threshold adjacent channels."""
    from scipy.sparse import csr_array

    from mne.stats.cluster_level import _get_components

    # three channels in a line, with the diagonal set like find_ch_adjacency does
    ch_adjacency = csr_array(np.eye(3) + np.eye(3, k=1) + np.eye(3, k=-1))

    mask = np.array([[1, 0, 1], [0, 1, 0]], bool)
    assert_array_equal(_prune(ch_adjacency, mask, 0), mask)
    # isolated channels go, and neighbors in other slices do not count
    assert_array_equal(_prune(ch_adjacency, mask, 1), np.zeros_like(mask))
    # repeated until stable: only the middle of A-B-C has two neighbors, but once
    # the ends are dropped it has none left
    assert_array_equal(_prune(ch_adjacency, [[1, 1, 1]], 1), [[1, 1, 1]])
    assert_array_equal(_prune(ch_adjacency, [[1, 1, 1]], 2), [[0, 0, 0]])

    # a bridge: channel 2 alone at t1 and t2 joins two otherwise separate clusters
    bridge = np.array([[1, 0, 0, 1, 1], [1, 0, 0, 1, 1], [1, 1, 1, 1, 1]], bool).T
    adjacency = combine_adjacency(5, ch_adjacency)
    assert len(_get_components(bridge.ravel(), adjacency)) == 1
    pruned = _prune(ch_adjacency, bridge, 1)
    assert_array_equal(pruned[1:3, 2], False)
    assert pruned.sum() == bridge.sum() - 2
    assert len(_get_components(pruned.ravel(), adjacency)) == 2


def _prune(ch_adjacency, mask, k):
    """Prune a (n_slices, n_channels) mask."""
    from mne.stats.cluster_level import _prune_by_adjacent_channels

    flat = np.array(mask, bool).ravel()
    pruned = _prune_by_adjacent_channels(flat, ch_adjacency, k)
    return pruned.reshape(-1, ch_adjacency.shape[0])


@pytest.mark.parametrize(
    ("stat_fun", "unit"),
    [
        (ttest_1samp_no_p, "t"),
        (f_oneway, "F"),
        pytest.param(
            partial(_rm_anova_stat_fun, factor_levels=[2, 2], effects="A:B"),
            "F",
            id="rm_anova-F",
        ),
    ],
)
def test_cluster_result_plot_joint_units(stat_fun, unit):
    """Test plot_joint labels the statistic and does not rescale it to µV."""
    info = create_info(["Fz", "Cz", "Pz", "Oz"], 100, "eeg")
    result = ClusterResult(
        stat_obs=np.zeros((4, 10)),  # required keywords
        clusters=[],
        cluster_p_values=np.array([]),
        H0=np.array([]),
        stat_fun=stat_fun,
        n_permutations=1,
    )
    # mock a figure
    with mock.patch("mne.viz.evoked.plot_evoked_joint") as plot:
        result.plot_joint(info, np.arange(10) / 100, times=[0.02])
    for key in ("ts_args", "topomap_args"):
        assert plot.call_args.kwargs[key]["units"]["eeg"] == unit
        assert plot.call_args.kwargs[key]["scalings"] == dict(eeg=1.0)


def test_cluster_result_plot_joint_errors():
    """Test plot_joint rejects input it cannot plot."""
    info = create_info(["Fz", "Cz", "Pz", "Oz"], 100, "eeg")
    kwargs = dict(
        clusters=[],
        cluster_p_values=np.array([]),
        H0=np.array([]),
        stat_fun=ttest_1samp_no_p,
        n_permutations=1,
    )
    times = np.arange(10) / 100.0
    tfr = ClusterResult(stat_obs=np.zeros((4, 3, 10)), **kwargs)
    with pytest.raises(ValueError, match="Time-frequency results"):
        tfr.plot_joint(info, times)
    result = ClusterResult(stat_obs=np.zeros((4, 10)), **kwargs)
    with pytest.raises(ValueError, match="info has 2 channels"):
        result.plot_joint(create_info(["Fz", "Cz"], 100, "eeg"), times)
    with pytest.raises(ValueError, match="times_sec does not match"):
        result.plot_joint(info, times[:5])
    with pytest.raises(ValueError, match="times_sec does not match"):
        result.plot_joint(info, np.arange(10) / 50.0)  # wrong sfreq


def test_cluster_result_plot_joint_mask():
    """Test plot_joint highlights only significant clusters."""
    # TODO put in fixture if reused
    info = create_info(["Fz", "Cz", "Pz", "Oz"], 100, "eeg")
    times = np.arange(10) / 100.0
    sig = np.zeros((4, 10), bool)
    sig[:2, 2:5] = True  # Fz, Cz at 20-40 ms
    nonsig = np.zeros((4, 10), bool)
    nonsig[3, 7:9] = True
    stat_obs = 2.0 * sig
    stat_obs[1, 3] = -4.0  # |peak| of the significant cluster
    stat_obs[3, 8] = 9.0  # larger, but not significant
    result = ClusterResult(
        stat_obs=stat_obs,
        clusters=[sig, nonsig],
        cluster_p_values=np.array([0.01, 0.2]),
        H0=np.array([]),
        stat_fun=ttest_1samp_no_p,
        n_permutations=1,
    )

    def call(**kwargs):
        with mock.patch("mne.viz.evoked.plot_evoked_joint") as plot:
            result.plot_joint(info, times, **kwargs)
        return plot.call_args.kwargs

    # test sign mask is plotted (padding on both ends)
    kw = call()
    assert_array_equal(kw["topomap_args"]["mask"], sig)
    assert_allclose(kw["ts_args"]["highlight"], [(0.015, 0.045)])
    assert_allclose(kw["times"], [0.03])
    assert_array_equal(call(picks=["Cz", "Pz"])["topomap_args"]["mask"], sig[1:3])
    for alpha in (None, 0.001):  # test nothing to highlight
        kw = call(cluster_alpha=alpha)
        assert "mask" not in kw["topomap_args"] and "highlight" not in kw["ts_args"]
