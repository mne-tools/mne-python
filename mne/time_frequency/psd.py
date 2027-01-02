# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

from functools import partial

import numpy as np

from ..parallel import parallel_func
from ..utils import _check_option, _ensure_int, _pl, logger, verbose_static, warn
from ..utils.numerics import _mask_to_onsets_offsets


# adapted from SciPy
# https://github.com/scipy/scipy/blob/f71e7fad717801c4476312fe1e23f2dfbb4c9d7f/scipy/signal/_spectral_py.py#L2019  # noqa: E501
def _median_biases(n):
    # Compute the biases for 0 to max(n, 1) terms included in a median calc
    biases = np.ones(n + 1)
    # The original SciPy code is:
    #
    # def _median_bias(n):
    #     ii_2 = 2 * np.arange(1., (n - 1) // 2 + 1)
    #     return 1 + np.sum(1. / (ii_2 + 1) - 1. / ii_2)
    #
    # This is a sum over (n-1)//2 terms.
    # The ii_2 terms here for different n are:
    #
    # n=0: []  # 0 terms
    # n=1: []  # 0 terms
    # n=2: []  # 0 terms
    # n=3: [2]  # 1 term
    # n=4: [2]  # 1 term
    # n=5: [2, 4]  # 2 terms
    # n=6: [2, 4]  # 2 terms
    # ...
    #
    # We can get the terms for 0 through n using a cumulative summation and
    # indexing:
    if n >= 3:
        ii_2 = 2 * np.arange(1, (n - 1) // 2 + 1)
        sums = 1 + np.cumsum(1.0 / (ii_2 + 1) - 1.0 / ii_2)
        idx = np.arange(2, n) // 2 - 1
        biases[3:] = sums[idx]
    return biases


def _decomp_aggregate_mask(epoch, func, average, freq_sl):
    _, _, spect = func(epoch)
    spect = spect[..., freq_sl, :]
    # Do the averaging here (per epoch) to save memory
    if average == "mean":
        spect = np.nanmean(spect, axis=-1)
    elif average == "median":
        biases = _median_biases(spect.shape[-1])
        idx = (~np.isnan(spect)).sum(-1)
        spect = np.nanmedian(spect, axis=-1) / biases[idx]
    return spect


def _spect_func(epoch, func, freq_sl, average, *, output="power"):
    """Aux function."""
    # Process in chunks to balance vectorization (scipy.signal.spectrogram
    # handles multi-row input efficiently) against memory usage.
    kwargs = dict(func=func, average=average, freq_sl=freq_sl)
    if epoch.nbytes > 10e6:
        # Process in chunks of rows instead of one-by-one. Each chunk is
        # passed to spectrogram as a 2D array, which is much faster than
        # calling spectrogram per-row via np.apply_along_axis.
        n_rows = epoch.shape[0]
        # Target ~10 MB per chunk (same threshold as the original code)
        row_bytes = epoch[0].nbytes
        chunk_size = max(1, int(10e6 / row_bytes))
        parts = []
        for start in range(0, n_rows, chunk_size):
            parts.append(
                _decomp_aggregate_mask(epoch[start : start + chunk_size], **kwargs)
            )
        spect = np.concatenate(parts, axis=0)
    else:
        spect = _decomp_aggregate_mask(epoch, **kwargs)
    return spect


def _check_nfft(n, n_fft, n_per_seg, n_overlap):
    """Ensure n_fft, n_per_seg and n_overlap make sense."""
    if n_per_seg is None and n_fft > n:
        raise ValueError(
            "If n_per_seg is None n_fft is not allowed to be > "
            "n_times. If you want zero-padding, you have to set "
            f"n_per_seg to relevant length. Got n_fft of {n_fft} while"
            f" signal length is {n}."
        )
    n_per_seg = n_fft if n_per_seg is None or n_per_seg > n_fft else n_per_seg
    n_per_seg = n if n_per_seg > n else n_per_seg
    if n_overlap >= n_per_seg:
        raise ValueError(
            "n_overlap cannot be greater than n_per_seg (or n_fft). Got n_overlap "
            f"of {n_overlap} while n_per_seg is {n_per_seg}."
        )
    return n_fft, n_per_seg, n_overlap


def _check_return_generator(return_generator, x):
    """Disable return_generator for 1-D data, as there is no dimension to iterate."""
    if return_generator and x.ndim == 1:
        warn(
            "return_generator=True has no effect for 1-D input data, returning an "
            "array instead."
        )
        return False
    return return_generator


@verbose_static("n_jobs", "window_psd", "remove_dc", "return_generator_psd")
def psd_array_welch(
    x,
    sfreq,
    fmin=0,
    fmax=np.inf,
    n_fft=256,
    n_overlap=0,
    n_per_seg=None,
    n_jobs=None,
    average="mean",
    window="hamming",
    remove_dc=True,
    *,
    output="power",
    return_generator=False,
    verbose=None,
):
    """Compute power spectral density (PSD) using Welch's method.

    Welch's method is described in :footcite:t:`Welch1967`.

    Parameters
    ----------
    x : array, shape=(..., n_times)
        The data to compute PSD from.
    sfreq : float
        The sampling frequency.
    fmin : float
        The lower frequency of interest.
    fmax : float
        The upper frequency of interest.
    n_fft : int
        The length of FFT used, must be ``>= n_per_seg`` (default: 256).
        The segments will be zero-padded if ``n_fft > n_per_seg``.
    n_overlap : int
        The number of points of overlap between segments. Will be adjusted
        to be <= n_per_seg. The default value is 0.
    n_per_seg : int | None
        Length of each Welch segment (windowed with a Hamming window). Defaults
        to None, which sets n_per_seg equal to n_fft.
    n_jobs : int | None
        The number of jobs to run in parallel. If ``-1``, it is set
        to the number of CPU cores. Requires the :mod:`joblib` package.
        ``None`` (default) is a marker for 'unset' that will be interpreted
        as ``n_jobs=1`` (sequential execution) unless the call is performed under
        a :class:`joblib:joblib.parallel_config` context manager that sets another
        value for ``n_jobs``.
    average : str | None
        How to average the segments. If ``mean`` (default), calculate the
        arithmetic mean. If ``median``, calculate the median, corrected for
        its bias relative to the mean. If ``None``, returns the unaggregated
        segments. Must be ``None`` when ``output="complex"``.

        .. versionadded:: 0.19.0
        .. versionchanged:: 1.14
           ``"mean"`` and ``"median"`` are not supported when
           ``output="complex"``.
    window : str | float | tuple
        Windowing function to use. See :func:`scipy.signal.get_window`.

        .. versionadded:: 0.22.0
    remove_dc : bool
        If ``True``, the mean is subtracted from each segment before computing
        its spectrum.

    output : str
        The format of the returned ``psds`` array, ``'complex'`` or
        ``'power'``:

        * ``'power'`` : the power spectral density is returned.
        * ``'complex'`` : the complex fourier coefficients are returned per
          window.

        .. versionadded:: 1.4.0
    return_generator : bool
        If ``True``, return the spectra as a generator over the first dimension of
        ``x``. This avoids holding the spectra of all items in memory at once. Has no
        effect if ``x`` is 1-D array of shape ``(times, )``.

        .. versionadded:: 1.14
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    Returns
    -------
    psds : ndarray | generator, shape (..., n_freqs) or (..., n_freqs, n_segments)
        The power spectral densities. If ``average='mean`` or
        ``average='median'``, the returned array will have the same shape
        as the input data plus an additional frequency dimension.
        If ``average=None``, the returned array will have the same shape as
        the input data plus two additional dimensions corresponding to
        frequencies and the unaggregated segments, respectively. If
        ``return_generator=True``, a generator yielding these arrays for each item along
        the first dimension of ``x``.
    freqs : ndarray, shape (n_freqs,)
        The frequencies.

    Notes
    -----
    .. versionadded:: 0.14.0

    References
    ----------
    .. footbibliography::
    """
    from scipy.signal import spectrogram

    _check_option("average", average, (None, False, "mean", "median"))
    _check_option("output", output, ("power", "complex"))
    return_generator = _check_return_generator(return_generator, x)
    detrend = "constant" if remove_dc else False
    mode = "complex" if output == "complex" else "psd"
    n_fft = _ensure_int(n_fft, "n_fft")
    n_overlap = _ensure_int(n_overlap, "n_overlap")
    if n_per_seg is not None:
        n_per_seg = _ensure_int(n_per_seg, "n_per_seg")
    if average is False:
        average = None
    if output == "complex" and average is not None:
        raise ValueError(f'average must be None when output="complex", got {average}.')

    dshape = x.shape[:-1]
    n_times = x.shape[-1]
    x = x.reshape(-1, n_times)

    # Prep the PSD
    n_fft, n_per_seg, n_overlap = _check_nfft(n_times, n_fft, n_per_seg, n_overlap)
    win_size = n_fft / float(sfreq)
    logger.info(f"Effective window size : {win_size:0.3f} (s)")
    freqs = np.arange(n_fft // 2 + 1, dtype=float) * (sfreq / n_fft)
    freq_mask = (freqs >= fmin) & (freqs <= fmax)
    if not freq_mask.any():
        raise ValueError(f"No frequencies found between fmin={fmin} and fmax={fmax}")
    freq_sl = slice(*(np.where(freq_mask)[0][[0, -1]] + [0, 1]))
    del freq_mask
    freqs = freqs[freq_sl]

    step = max(int(n_per_seg) - int(n_overlap), 1)
    if n_times >= n_per_seg:
        n_segments = 1 + (n_times - n_per_seg) // step
        analyzed_end = step * (n_segments - 1) + n_per_seg
    else:
        n_segments = 0
        analyzed_end = 0

    nan_mask_full = np.isnan(x)
    nan_present = nan_mask_full.any()
    if nan_present:
        good_mask_full = ~nan_mask_full
        aligned_nan = np.allclose(good_mask_full, good_mask_full[[0]], equal_nan=True)
    else:
        aligned_nan = False

    if analyzed_end > 0:
        # Inf always counts as non-finite per-channel
        nonfinite_mask = np.isinf(x[..., :analyzed_end])
        # NaNs count per-channel only if NOT aligned (i.e., not annotations)
        if nan_present and not aligned_nan:
            nonfinite_mask |= nan_mask_full[..., :analyzed_end]
        bad_ch = nonfinite_mask.any(axis=-1)
    else:
        bad_ch = np.zeros(x.shape[0], dtype=bool)

    if bad_ch.any():
        warn(
            "Non-finite values (NaN/Inf) detected in some channels; PSD for "
            "those channels will be NaN.",
        )
        # avoid downstream NumPy warnings by zeroing bad channels;
        # will overwrite their PSD rows with NaN at the end
        x = x.copy()
        x[bad_ch] = 0.0

    # Parallelize across first N-1 dimensions
    logger.debug(
        f"Spectogram using {n_fft}-point FFT on {n_per_seg} samples with "
        f"{n_overlap} overlap and {window} window"
    )

    parallel, my_spect_func, n_jobs = parallel_func(_spect_func, n_jobs=n_jobs)
    _func = partial(
        spectrogram,
        detrend=detrend,
        noverlap=n_overlap,
        nperseg=n_per_seg,
        nfft=n_fft,
        fs=sfreq,
        window=window,
        mode=mode,
    )
    if nan_present and aligned_nan:
        # Aligned NaNs across channels → treat as bad annotations.
        good_mask = ~nan_mask_full
        spans = list(zip(*_mask_to_onsets_offsets(good_mask[0])))
        # Weights reflect the number of samples used from each span (trailing
        # samples that do not fill a whole window are discarded).
        step = n_per_seg - n_overlap
        span_lengths = [t_off - t_ons for t_ons, t_off in spans]
        weights = [
            w if w < n_per_seg else w - ((w - n_overlap) % step) for w in span_lengths
        ]
        # A span shorter than n_per_seg is analyzed with a window shrunk to its
        # length and n_overlap clamped below it (SciPy shrinks nperseg but not
        # noverlap, then raises; gh-13039). n_fft is unchanged, and SciPy zero-pads
        # each segment to n_fft, so every span lands on the same frequency grid;
        # short spans just get coarser resolution. A fixed-length window array
        # cannot be shrunk, so that combination raises a clear error instead.
        n_short = sum(w < n_per_seg for w in span_lengths)
        if n_short and not isinstance(window, (str, tuple)):
            raise ValueError(
                f"{n_short} good data span{_pl(n_short)} shorter than n_per_seg "
                f"({n_per_seg}) cannot be analyzed with a fixed-length window array; "
                "pass a window name or tuple, or reduce n_per_seg."
            )
        if n_short:
            warn(
                f"{n_short} good data span{_pl(n_short)} shorter than n_per_seg "
                f"({n_per_seg}) analyzed with a reduced window (lower spectral "
                "resolution); reduce n_per_seg to silence this warning."
            )
        funcs = [
            partial(_func, nperseg=min(w, n_per_seg), noverlap=min(n_overlap, w - 1))
            for w in span_lengths
        ]
        agg_func = partial(np.average, weights=weights)
        if n_jobs > 1:
            logger.info(
                f"Data split into {len(spans)} (probably unequal) chunks due to "
                '"bad_*" annotations. Parallelization may be sub-optimal.'
            )

    else:
        # Either no NaNs, or NaNs are not aligned across channels.
        if nan_present and not aligned_nan:
            logger.info(
                "NaN masks are not aligned across channels; treating NaNs as "
                "per-channel contamination."
            )
        spans = None  # split across signals instead
        agg_func = np.concatenate
        funcs = [_func] * n_jobs

    # Non-finite values and NaN alignment are checked across all of x above, so
    # results are the same whether or not we return a generator
    x = x.reshape(dshape + (n_times,))
    bad_ch = bad_ch.reshape(dshape)
    kwargs = dict(
        parallel=parallel,
        spect_func=my_spect_func,
        funcs=funcs,
        spans=spans,
        agg_func=agg_func,
        n_jobs=n_jobs,
        freq_sl=freq_sl,
        n_freqs=len(freqs),
        average=average,
        output=output,
    )
    if return_generator:
        psds = (_psd_welch(x_, bad_, **kwargs) for x_, bad_ in zip(x, bad_ch))
    else:
        psds = _psd_welch(x, bad_ch, **kwargs)
    return psds, freqs


def _psd_welch(
    x,
    bad_ch,
    *,
    parallel,
    spect_func,
    funcs,
    spans,
    agg_func,
    n_jobs,
    freq_sl,
    n_freqs,
    average,
    output,
):
    """Compute Welch PSDs of (pre-checked) data with arbitrary leading dimensions."""
    dshape = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    if spans is None:
        x_splits = [arr for arr in np.array_split(x, n_jobs) if arr.size != 0]
    else:
        x_splits = [x[..., t_ons:t_off] for t_ons, t_off in spans]
    # if splitting across signals, funcs are identical and zip truncates them
    f_spect = parallel(
        spect_func(d, func=fn, freq_sl=freq_sl, average=average, output=output)
        for d, fn in zip(x_splits, funcs)
    )
    psds = agg_func(f_spect, axis=0)
    shape = dshape + (n_freqs,)
    if average is None:
        shape = shape + (-1,)

    psds[np.reshape(bad_ch, -1)] = np.nan

    psds = psds.reshape(shape, copy=False)
    return psds
