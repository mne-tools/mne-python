"""
.. _tut-new-cluster-test-api:

===============================================================
Group-level cluster permutation testing with formula contrasts
===============================================================

Run a cluster-based permutation test on evoked data from several subjects,
specifying the contrast with a Wilkinson (R-style) formula. By the end you
will have run a paired *t*-test across subjects and inspected the cluster
permutation results.

You will:

- load evoked data from multiple subjects
- build a long-format dataframe with one row per subject and condition
- run :func:`mne.stats.cluster_test` with a Wilkinson-notation formula
- inspect the cluster permutation results
"""
# Author: Carina Forster <carinaforster0611@gmail.com>
#
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

# %%
# Load the required packages
# --------------------------

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mne

# %%
# Load evoked data for multiple subjects
# --------------------------------------
#
# We use the P3b data from the freely available ERP CORE dataset: a visual
# oddball task contrasting rare *target* stimuli with frequent *non-target*
# stimuli. Each subject has an evoked response for both conditions; five
# subjects are included here.

# path to the P3 dataset
path_to_p3 = mne.datasets.misc.data_path() / "ERP_CORE" / "P3"

# participant IDs available in this dataset (15 to 19)
participant_ids = range(15, 20)

# load each subject's evoked data into a list
evokeds_allsubs = []
for pid in participant_ids:
    # filename with the ID zero-padded to three digits
    filename_p3 = f"sub-{pid:03d}_ses-P3_task-P3_ave.fif"
    p3_file_path = Path(path_to_p3) / filename_p3
    evokeds = mne.read_evokeds(p3_file_path)
    evokeds_allsubs.append(evokeds)

# split the two conditions into separate per-subject lists
target_only = [evoked[0] for evoked in evokeds_allsubs]
non_target_only = [evoked[1] for evoked in evokeds_allsubs]

# %%
# Inspect the contrast before testing
# -----------------------------------
#
# Before running any statistics, look at the effect you are about to test.
# We form the per-subject difference (target minus non-target) and plot its
# grand average. A positive deflection means targets evoke the stronger
# response.

diff_evoked = [
    mne.combine_evoked([evoked_target, evoked_non_target], weights=[1, -1])
    for evoked_target, evoked_non_target in zip(target_only, non_target_only)
]

grand_avg_diff = mne.grand_average(diff_evoked)
grand_avg_diff.plot()
grand_avg_diff.plot_topomap()

# %%
# You should see the largest difference around 400 ms over central-parietal
# channels -- the expected P3b effect, stronger for target stimuli. This is the
# contrast the cluster test will evaluate formally.
#
# ``diff_evoked`` is used only for this visualization. The cluster test below
# works from a dataframe holding *both* conditions and forms the contrast from
# the formula.

# %%
# Build the dataframe for the cluster test
# ----------------------------------------
#
# The formula interface takes a long-format :class:`pandas.DataFrame` with one
# row per observation. Each row holds one subject's evoked response for one
# condition, so every subject contributes two rows (target and non-target).
# Every subject must contribute the same set of conditions. The columns are:
#
# - ``evoked``: the single-subject :class:`~mne.Evoked` object
# - ``condition``: the condition label, referenced by the formula
# - ``subject_index``: identifies which observations are paired within a subject

evokeds_conditions = target_only + non_target_only
conditions = ["target"] * len(target_only) + ["non-target"] * len(non_target_only)
subject_index = list(participant_ids) * 2

df = pd.DataFrame(
    {
        "evoked": evokeds_conditions,
        "condition": conditions,
        "subject_index": subject_index,
    }
)
df

# %%
# Run the cluster test with a formula
# -----------------------------------
#
# The contrast is written as a Wilkinson (R-style) formula, the same notation
# used by R's ``lmer``/``glmer``. Here ``"evoked ~ condition"`` models the
# evoked response as a function of condition: ``condition`` is categorical and
# is dummy-coded automatically, and an intercept is included implicitly.

formula = "evoked ~ condition"

# Passing ``within_id="subject_index"`` makes this a within-subject (paired)
# test: the two conditions are subtracted within each subject and the resulting
# differences are tested against zero (a one-sample t-test), with the null
# distribution built by sign-flipping those per-subject differences. Because we
# set ``non-target`` as the reference, the difference is formed as
# target minus non-target. Not setting the reference explicitly will order the contrast
# levels alphabetically and the reference will be target.

cluster_result = mne.stats.cluster_test(
    df=df,
    formula=formula,
    within_id="subject_index",
    reference="non-target",
    out_type="mask",
)

# We leave ``adjacency`` at its default of ``"auto"``, which reads the sensor
# locations from the data to decide which channels are neighbors, and treats
# consecutive time points as neighbors. Clusters can therefore grow across both
# neighboring sensors and adjacent time points. If your data have no montage,
# ``"auto"`` will say so rather than guess; you can then set one, or build the
# matrix yourself with :func:`mne.channels.find_ch_adjacency` and
# :func:`mne.stats.combine_adjacency`.
#
# With ``adjacency="auto"`` you can also pass ``min_adjacent_channels``, which is
# introduced in the last section of this tutorial.

print(f"Smallest cluster p-value: {cluster_result.cluster_p_values.min():.4f}")

# %%
# The smallest cluster p-value is about 0.06, so no cluster is significant at
# alpha = 0.05 -- and with five subjects none ever could be. Here is why.
#
# The null distribution is built by sign-flipping the five per-subject
# difference scores. There are ``2 ** 5 = 32`` ways to assign signs, but
# flipping every sign only mirrors the partition, so just ``2 ** (5 - 1) = 16``
# are distinct. Because the test is exact, all 16 are evaluated rather than
# sampled at random -- which is why ``cluster_result.n_permutations`` below
# reports 16 rather than the 1024 requested by default. Fifteen of those are
# surrogates (you will see ``15/15`` in the progress log); the sixteenth is the
# arrangement actually observed.
#
# The finest p-value this can resolve is therefore ``1 / 16 = 0.0625``, so even the
# most extreme possible cluster lands just above 0.05. The near-0.0625 result
# means the observed cluster *was* the most extreme one -- there is simply not
# enough data to reach significance. Detecting an effect here would need more
# subjects; that, not the specific p-value, is the takeaway.

# %%
# Inspect the results
# -------------------
#
# The result object carries the observed test statistic for every channel and
# time point, the clusters found in the data, and one p-value per cluster.
# Each p-value says how often a cluster at least this large appeared when the
# condition labels were shuffled.

print(f"Number of permutations run: {cluster_result.n_permutations}")
print(f"Cluster p-values: {cluster_result.cluster_p_values}")

# %%
# We plot the observed t-values as a joint plot: a butterfly plot of the
# t-value time course of every channel, with topographic maps below.
# Because the contrast is target minus non-target, positive t-values mean a
# stronger response to targets, matching the difference plotted earlier.
#
# Clusters with a p-value below ``cluster_alpha`` (0.05 by default) are
# highlighted. In the butterfly plot, the time windows covered by these
# clusters are shaded, and on the topomaps the sensors that belong to them are
# marked. The topomaps are placed at the peaks of the strongest highlighted
# clusters (at most five). Pass ``cluster_alpha=None`` to plot the test
# statistic without highlighting; the topomaps are then placed at the largest
# peaks of the global field power instead.
#
# No cluster is significant here (see above), so we pass ``cluster_alpha=1.0``
# to highlight *all* clusters. This only shows where the clusters are; it does
# not mean they are significant.
#
# .. warning::
#    The cluster test tells us that the two conditions differ, but not
#    *where* or *when*. The highlighted region shows the extent of the
#    clusters. It does not mean that every highlighted channel
#    and time point shows a significant effect, nor that the effect starts
#    or ends exactly at the cluster's edges
#    :footcite:`Sassenhagen2019`.

info = df["evoked"][0].info
times = df["evoked"][0].times

fig = cluster_result.plot_joint(
    info=info,
    times_sec=times,
    cluster_alpha=1.0,
    show=False,
)

# %%
# Drop isolated locations with ``min_adjacent_channels``
# ------------------------------------------------------
#
# Applying a threshold at every channel and time point leaves many small clusters by
# chance alone. With ``min_adjacent_channels=k`` a location is kept only if at least
# ``k`` adjacent channels also exceed the threshold at the same time point (adjacent
# channels are those found by ``adjacency="auto"``). Dropping a location can leave its
# neighbors short of adjacent channels in turn, so this is repeated until no more
# are dropped. The same rule is applied to the observed data and to every
# permutation. It requires ``adjacency="auto"`` with MNE objects, which provide the
# sensor adjacency.
#
# Here we require two adjacent channels and compare the clusters with and without it.
# Only the t-values inside a cluster are shown.

results = {
    0: cluster_result,
    2: mne.stats.cluster_test(
        df=df,
        formula=formula,
        within_id="subject_index",
        reference="non-target",
        min_adjacent_channels=2,
        out_type="mask",
    ),
}


ch_names = info["ch_names"]
vlim = np.abs(cluster_result.stat_obs).max()
cmap = plt.get_cmap("RdBu_r").with_extremes(bad="0.92")
fig, axes = plt.subplots(1, 2, sharey=True, layout="constrained")
for ax, (min_adjacent, result) in zip(axes, results.items()):
    in_cluster = np.any(result.clusters, axis=0)
    im = ax.imshow(
        np.where(in_cluster, result.stat_obs, np.nan),
        aspect="auto",
        origin="lower",
        extent=[times[0], times[-1], 0, len(ch_names)],
        cmap=cmap,
        vmin=-vlim,
        vmax=vlim,
    )
    ax.set_title(
        f"min_adjacent_channels={min_adjacent}\n{len(result.clusters)} clusters"
    )
    ax.set_xlabel("time (s)")
axes[0].set_yticks(np.arange(len(ch_names)) + 0.5)
axes[0].set_yticklabels(ch_names)
axes[0].set_ylabel("channel")
fig.colorbar(im, ax=axes, label="t-value")

# %%
# The large cluster around the P3b effect remains, and so do most of its locations.
# The clusters that vanish are the small ones, made of a few locations with no
# adjacent channel above the threshold. The number of clusters is printed in each
# title. Requiring more adjacent channels removes more, and with a high enough value
# no cluster is left.
