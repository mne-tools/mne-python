"""
=========================================
Detect channel-specific muscle artifacts
=========================================

Muscle activity affecting neighbouring channels can be diluted
when scores are aggregated across all sensors.

This synthetic example illustrates channel-specific detection
using spatially clustered high-frequency activity. It is not
a physiological model or a performance benchmark.
"""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

# %%

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from mne import create_info
from mne.channels import make_standard_montage
from mne.io import RawArray
from mne.preprocessing import annotate_muscle_zscore

# %%
# Simulate high-frequency activity across neighbouring electrodes.

rng = np.random.default_rng(42)
sfreq = 500
names = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "FC5",
    "FC1",
    "FC2",
    "FC6",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "CP5",
    "CP1",
    "CP2",
    "CP6",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "Oz",
    "O2",
]

data = rng.normal(0, 3e-6, (len(names), 15000))
montage = make_standard_montage("fsaverage_1005")
positions = montage.get_positions()["ch_pos"]

sos = butter(4, (110, 140), fs=sfreq, btype="bandpass", output="sos")

clusters = []

for center, start, stop in [("T7", 5, 9), ("T8", 12, 29)]:
    distances = np.array(
        [np.linalg.norm(positions[name] - positions[center]) for name in names]
    )

    picks = np.argsort(distances)[:5]
    weights = np.exp(-0.5 * (distances[picks] / 0.05) ** 2)

    first = int(start * sfreq)
    last = int(stop * sfreq)
    length = last - first

    common = rng.standard_normal(length)
    independent = rng.standard_normal((len(picks), length))

    artifact = sosfiltfilt(sos, 0.7 * common + 0.3 * independent, axis=-1)
    artifact *= 25e-6 / artifact.std(axis=-1, keepdims=True)

    data[picks, first:last] += weights[:, None] * artifact
    clusters.append((center, start, stop, picks))

raw = RawArray(data, create_info(names, sfreq, "eeg"))
raw.set_montage(montage)

# %%
# Compare global and channel-specific scores.
# Thresholds are illustrative, not matched operating points.

global_threshold = 4
channel_threshold = 6

global_annotations, global_scores = annotate_muscle_zscore(
    raw, threshold=global_threshold
)

channel_annotations, channel_scores = annotate_muscle_zscore(
    raw,
    method="channelwise",
    threshold=channel_threshold,
    baseline=(0, 4),
)

# %%
# Plot the global score and scores from the two electrode clusters.

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")

axes[0].plot(raw.times, global_scores)
axes[0].axhline(global_threshold, color="r", linestyle="--")
axes[0].set(title="Global muscle score", ylabel="Z-score")

for ax, (center, start, stop, picks) in zip(axes[1:], clusters):
    for pick in picks:
        ax.plot(raw.times, channel_scores[pick], label=names[pick])

    ax.axhline(channel_threshold, color="r", linestyle="--")
    ax.axvspan(start, stop, alpha=0.15, color="orange")
    ax.axvspan(0, 4, alpha=0.15, color="green")
    ax.set(title=f"Electrode cluster around {center}", ylabel="Z-score")
    ax.legend(loc="upper left", ncol=5)

axes[-1].set_xlabel("Time (s)")

# %%
# The green interval is the reference period.
# Orange intervals indicate simulated high-frequency activity.
# This example illustrates detector behaviour, not superiority.

print("Global annotations:", len(global_annotations))
print("Channel-specific annotations:", len(channel_annotations))

plt.show()
