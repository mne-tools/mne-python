"""
==========================================
Detect focal and persistent muscle artifacts
==========================================

Muscle activity affecting only a few channels can be difficult to
detect when muscle scores are aggregated across all channels.

This example demonstrates channel-specific robust muscle scores
using a reference interval without injected artifacts.
"""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

# %%

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from mne import create_info
from mne.io import RawArray
from mne.preprocessing import annotate_muscle_zscore

# %%
# Generate synthetic EEG with focal and persistent high-frequency activity.

rng = np.random.default_rng(42)
sfreq = 500
n_channels = 32
n_times = 15000

data = rng.normal(0, 3e-6, (n_channels, n_times))

sos = butter(4, (110, 140), fs=sfreq, btype="bandpass", output="sos")

for channel, start, stop in [(0, 5, 9), (1, 5, 29)]:
    first = int(start * sfreq)
    last = int(stop * sfreq)

    artifact = sosfiltfilt(sos, rng.standard_normal(last - first))
    artifact *= 25e-6 / artifact.std()
    data[channel, first:last] += artifact

names = [f"EEG{i:03d}" for i in range(n_channels)]
raw = RawArray(data, create_info(names, sfreq, "eeg"))

# %%
# Compare the existing global score with channel-specific robust scores.
# Thresholds are illustrative and should be calibrated for each dataset.

global_threshold = 4
robust_threshold = 6

global_annotations, global_scores = annotate_muscle_zscore(
    raw, threshold=global_threshold
)

robust_annotations, robust_scores = annotate_muscle_zscore(
    raw,
    threshold=robust_threshold,
    method="robust",
    baseline=(0, 4),
)

# %%
# Visualize the injected intervals and detection scores.

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")

axes[0].plot(raw.times, global_scores)
axes[0].axhline(global_threshold, color="r", linestyle="--")
axes[0].set(title="Global muscle score", ylabel="Z-score")

for ax, channel, stop in [
    (axes[1], 0, 9),
    (axes[2], 1, 29),
]:
    ax.plot(raw.times, robust_scores[channel])
    ax.axhline(robust_threshold, color="r", linestyle="--")
    ax.axvspan(5, stop, alpha=0.15, color="orange")
    ax.axvspan(0, 4, alpha=0.15, color="green")
    ax.set(
        title=f"Channel-specific score: {names[channel]}",
        ylabel="Robust score",
    )

axes[-1].set_xlabel("Time (s)")

# %%
# Inspect channel-specific annotations.
#
# The green interval is the reference period. Orange intervals indicate
# injected high-frequency activity. These synthetic signals illustrate
# detector behavior, rather than establish clinical performance.

print("Global annotations:", len(global_annotations))
print("Channel-specific annotations:", len(robust_annotations))

for annotation in robust_annotations:
    print(annotation)

plt.show()
