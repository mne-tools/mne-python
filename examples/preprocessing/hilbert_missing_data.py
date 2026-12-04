"""
==============================================
Hilbert transformation with missing EEG samples
==============================================

Transform finite signal segments independently when samples are missing.
Segmentation preserves available samples but can introduce edge artifacts.
"""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import matplotlib.pyplot as plt
import numpy as np

import mne

sfreq = 500
times = np.arange(5000) / sfreq

signal = (
    (1 + 0.5 * np.sin(2 * np.pi * 0.5 * times)) * np.sin(2 * np.pi * 20 * times) * 1e-6
)

info = mne.create_info(["EEG001"], sfreq, "eeg")
clean = mne.io.RawArray(signal[None, :].copy(), info)

reference = clean.copy().apply_hilbert(envelope=True)

damaged = signal.copy()
damaged[2000:2500] = np.nan
raw = mne.io.RawArray(damaged[None, :], info)

default = raw.copy().apply_hilbert(envelope=True)
segmented = raw.copy().apply_hilbert(envelope=True, nan_policy="segment")

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), layout="constrained")

axes[0].plot(times, damaged * 1e6)
axes[0].set_title("Input signal with missing samples")

axes[1].plot(times, default.get_data()[0] * 1e6)
axes[1].set_title("Default Hilbert transform: all samples are NaN")

axes[2].plot(
    times,
    reference.get_data()[0] * 1e6,
    label="Complete-signal reference",
)
axes[2].plot(
    times,
    segmented.get_data()[0] * 1e6,
    "--",
    label="Segmented envelope",
)
axes[2].set_title("Segmented Hilbert transform")
axes[2].legend()
axes[2].set_xlabel("Time (s)")

for ax in axes:
    ax.axvspan(4, 5, color="gray", alpha=0.2)
    ax.set_ylabel("Amplitude (µV)")

plt.show()
