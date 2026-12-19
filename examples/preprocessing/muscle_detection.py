"""
.. _ex-muscle-artifacts:

=========================
Annotate muscle artifacts
=========================

Muscle contractions produce high frequency activity that can mask brain signal
of interest. Muscle artifacts can be produced when clenching the jaw,
swallowing, or twitching a cranial muscle. Muscle artifacts are most
noticeable in the range of 110-140 Hz.

This example uses :func:`~mne.preprocessing.annotate_muscle_zscore` to annotate
segments where muscle activity is likely present. This is done by band-pass
filtering the data in the 110-140 Hz range. Then, the envelope is taken using
the hilbert analytical signal to only consider the absolute amplitude and not
the phase of the high frequency signal. The envelope is z-scored and summed
across channels and divided by the square root of the number of channels.
Because muscle artifacts last several hundred milliseconds, a low-pass filter
is applied on the averaged z-scores at 4 Hz, to remove transient peaks.
Segments above a set threshold are annotated as ``BAD_muscle``. In addition,
the ``min_length_good`` parameter determines the cutoff for whether short
spans of "good data" in between muscle artifacts are included in the
surrounding "BAD" annotation.

"""
# Authors: Adonay Nunes <adonay.s.nunes@gmail.com>
#          Luke Bloy <luke.bloy@gmail.com>
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

# %%

import matplotlib.pyplot as plt
import numpy as np

from mne.datasets.brainstorm import bst_auditory
from mne.io import read_raw_ctf
from mne.preprocessing import annotate_muscle_zscore

# Load data
data_path = bst_auditory.data_path()
raw_fname = data_path / "MEG" / "bst_auditory" / "S01_AEF_20131218_01.ds"

raw = read_raw_ctf(raw_fname, preload=False)

raw.crop(130, 160).load_data()  # just use a fraction of data for speed here
raw.resample(300, npad="auto")

# %%
# Notch filter the data:
#
# .. note::
#     If line noise is present, you should perform notch-filtering *before*
#     detecting muscle artifacts. See :ref:`tut-section-line-noise` for an
#     example.

notch_freqs = np.array([60, 120])
raw.notch_filter(notch_freqs, notch_widths=notch_freqs / 200.0)

# %%

# The threshold is data dependent, check the optimal threshold by plotting
# ``scores_muscle``.
threshold_muscle = 5  # z-score
# Choose one channel type, if there are axial gradiometers and magnetometers,
# select magnetometers as they are more sensitive to muscle activity.
annot_muscle, scores_muscle = annotate_muscle_zscore(
    raw,
    ch_type="mag",
    threshold=threshold_muscle,
    min_length_good=0.2,
    filter_freq=[110, 140],
)

# %%
# Plot muscle z-scores across recording
# --------------------------------------------------------------------------

fig, ax = plt.subplots()
ax.plot(raw.times, scores_muscle)
ax.axhline(y=threshold_muscle, color="r")
ax.set(xlabel="time, (s)", ylabel="zscore", title="Muscle activity")
# %%
# View the annotations
# --------------------------------------------------------------------------
order = np.arange(144, 164)
# Keep the original recording available for channelwise detection.
raw.copy().set_annotations(annot_muscle).plot(start=5, duration=20, order=order)

# %%
# Choose a channelwise threshold
# ------------------------------
# Muscle activity affecting a small group of sensors can be difficult to
# identify in the global score. We can also examine each channel separately
# by setting ``method="channelwise"``.
#
# The global method sums the channel scores and divides by the square root
# of the number of channels. Since the channelwise method omits this step,
# a threshold chosen for the global score may be unsuitable here.
_, channel_scores = annotate_muscle_zscore(raw, ch_type="mag", method="channelwise")

# %%
# Inspect the distribution of scores across all good magnetometers.
# We use the 99th and 99.9th percentiles to explore two points in the
# upper tail. Even clean recordings have an upper tail, so these values
# are starting points for visual inspection.
scores = channel_scores[np.isfinite(channel_scores)]
thresholds = np.percentile(scores, [99, 99.9])

fig, ax = plt.subplots(layout="constrained")
ax.hist(scores, bins=100, log=True)
for percentile, threshold, color in zip((99, 99.9), thresholds, ("C1", "C2")):
    ax.axvline(
        threshold,
        color=color,
        label=f"{percentile}th percentile ({threshold:.2f})",
    )
ax.set(xlabel="Channelwise score", ylabel="Channel samples (log scale)")
ax.legend()

# %%
# Compare the resulting annotations
# ---------------------------------
# Several sensors show elevated scores around 15 to 16 seconds into the
# cropped recording. Inspect the same three sensors at both thresholds
# to see which intervals remain flagged as the threshold increases.
picks = ["MLT22-4408", "MLT31-4408", "MRF46-4408"]
data, times = raw.get_data(picks=picks, tmin=14, tmax=17, return_times=True, units="fT")

# Remove the mean of each displayed trace to make fluctuations easier to see.
data -= data.mean(axis=1, keepdims=True)

fig, axes = plt.subplots(
    len(picks), 2, sharex=True, sharey="row", figsize=(10, 6), layout="constrained"
)

for column, threshold, color in zip(axes.T, thresholds, ("C1", "C2")):
    annotations, _ = annotate_muscle_zscore(
        raw,
        ch_type="mag",
        method="channelwise",
        threshold=threshold,
        min_length_good=0.2,
    )
    flagged = {name for names in annotations.ch_names for name in names}
    column[0].set_title(
        f"Threshold {threshold:.2f}\n"
        f"{len(flagged)} channels, {len(annotations)} segments overall"
    )

    # Align the annotations with the cropped recording and shade only
    # the intervals assigned to each displayed sensor.
    annotated = raw.copy().set_annotations(annotations)
    for ax, name, trace in zip(column, picks, data):
        ax.plot(times, trace, color="k", lw=0.6)
        for ann in annotated.annotations:
            if name in ann["ch_names"]:
                start = ann["onset"] - raw.first_time
                ax.axvspan(start, start + ann["duration"], color=color, alpha=0.3)
        ax.set_xlim(times[0], times[-1])

for ax, name in zip(axes[:, 0], picks):
    ax.set_ylabel(f"{name}\n(fT)")
fig.supxlabel("Time (s)")

# %%
# The lower threshold flags more channels and longer intervals. Raising
# it retains stronger peaks but can miss weaker activity. Inspect the
# flagged intervals alongside neighbouring sensors before deciding which
# threshold is appropriate for your recording.
