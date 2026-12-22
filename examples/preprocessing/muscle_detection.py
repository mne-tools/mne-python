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

from mne import make_fixed_length_epochs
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
raw.copy().set_annotations(annot_muscle).plot(start=5, duration=20, order=order)

# %%
# Inspect individual sensors
# --------------------------
# Activity confined to a few sensors can be diluted in the combined score.
# Use one-second windows to see whether high power persists over time.
# Compare magnetometers with each other and inspect the three with the
# highest average power in the muscle band.
mag = raw.copy().pick("mag", exclude="bads")
epochs = make_fixed_length_epochs(mag, duration=1, proj=False, preload=True)
spectrum = epochs.compute_psd(method="welch", fmin=80, fmax=145, n_fft=300)
psd, freqs = spectrum.get_data(return_freqs=True)
band = (freqs >= 110) & (freqs <= 140)
mean_psd = psd.mean(axis=0)
picks = np.argsort(mean_psd[:, band].mean(axis=1))[-3:][::-1]

# %%
# Check for narrow peaks in the spectrum. The notch filter suppresses
# power near 120 Hz. Taking the median across frequency bins in each window
# reduces the influence of narrow peaks in the time plot. A noisy sensor
# can also show persistently elevated power, so inspect the traces too.
times = (epochs.events[:, 0] - mag.first_samp) / mag.info["sfreq"] + 0.5
power = np.median(psd[:, :, band], axis=2)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
left.axvspan(110, 140, color="0.9")
left.semilogy(freqs, np.median(mean_psd, axis=0), "k--", label="Sensor median")
right.semilogy(times, np.median(power, axis=1), "kx")
for idx in picks:
    left.semilogy(freqs, mean_psd[idx], label=mag.ch_names[idx])
    right.semilogy(times, power[:, idx], "o", ms=4)
left.set(xlabel="Frequency (Hz)", ylabel="Mean PSD (T²/Hz)")
right.set(xlabel="Time (s)", ylabel="Median PSD in 110-140 Hz (T²/Hz)")
left.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
right.set_title("Crosses show the sensor median")
mag.pick(picks)

# %%
# Score each sensor separately. We use two percentiles of the pooled
# scores to see how the choice of threshold affects the annotations.
# Even clean data have an upper tail, so these thresholds can flag
# clean segments. Use them only to illustrate how the results change.
sensors = [mag.copy().pick([name]) for name in mag.ch_names]
scores = [annotate_muscle_zscore(sensor)[1] for sensor in sensors]
thresholds = np.nanpercentile(scores, [99, 99.9])

fig, axes = plt.subplots(
    3, 3, figsize=(11, 6), sharex="col", width_ratios=[1, 2, 2], layout="constrained"
)
for row, sensor, score in zip(axes, sensors, scores):
    row[0].hist(score[np.isfinite(score)], bins=50, log=True)
    row[0].set_ylabel(sensor.ch_names[0])
    trace = sensor.get_data(units="fT")[0]
    for ax, threshold, color in zip(row[1:], thresholds, ("C1", "C2")):
        row[0].axvline(threshold, color=color)
        annotations, _ = annotate_muscle_zscore(
            sensor, threshold=threshold, min_length_good=0.2
        )
        ax.plot(sensor.times, trace, color="k", lw=0.5)
        annotated = sensor.copy().set_annotations(annotations)
        for ann in annotated.annotations:
            start = ann["onset"] - sensor.first_time
            ax.axvspan(
                start, start + ann["duration"], color=color, alpha=0.45, zorder=3
            )
        ax.set_xlim(0, sensor.times[-1])

axes[0, 0].set_title("Sample count (log scale)")
axes[-1, 0].set_xlabel("Score")
for column, threshold in zip(axes.T[1:], thresholds):
    column[0].set_title(f"Threshold {threshold:.2f}")
    column[-1].set_xlabel("Time (s)")

# %%
# Compare the shaded intervals with the traces (in fT) and inspect nearby
# sensors before rejecting data. Each sensor's envelope is standardized
# over the recording. Persistent activity can therefore raise the mean
# and standard deviation enough to escape detection at either threshold.
# If a sensor is contaminated throughout, consider marking it as bad.
