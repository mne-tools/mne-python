"""T-test with permutations."""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

from math import sqrt

import numpy as np

from ..parallel import parallel_func
from ..utils import (
    _check_if_nan,
    _legacy_rng,
    fill_doc_static,
    logger,
    verbose_static,
)


def _extreme_stat(X, X2, perms, dof_scaling, tail, step=1000):
    """Aux function for permutation_t_test (for parallel comp)."""
    n_samples = len(X)
    out = np.empty(len(perms))
    denom_scale = dof_scaling / sqrt(n_samples)
    for start in range(0, len(perms), step):
        p = perms[start : start + step]
        mus = np.dot(p, X) / float(n_samples)
        stds = np.sqrt(X2 - mus * mus) * denom_scale  # std with splitting
        out[start : start + step] = _t_extreme(mus / stds, tail)
    return out


def _t_extreme(T, tail):
    """Get the most extreme t-statistic in the direction(s) of the tail."""
    if tail == 0:
        return np.max(np.abs(T), axis=-1)
    elif tail == 1:
        return np.max(T, axis=-1)
    else:
        return np.min(T, axis=-1)


@_legacy_rng("seed")
@verbose_static("n_jobs", "rng", "seed_rng")
def permutation_t_test(
    X,
    n_permutations=10000,
    tail=0,
    n_jobs=None,
    verbose=None,
    *,
    rng=None,
    seed=None,
):
    """One sample/paired sample permutation test based on a t-statistic.

    This function can perform the test on one variable or
    simultaneously on multiple variables. When applying the test to multiple
    variables, the "tmax" method is used for adjusting the p-values of each
    variable for multiple comparisons. Like Bonferroni correction, this method
    adjusts p-values in a way that controls the family-wise error rate.
    However, the permutation method will be more
    powerful than Bonferroni correction when different variables in the test
    are correlated (see :footcite:`NicholsHolmes2002`).

    Parameters
    ----------
    X : array, shape (n_samples, n_tests)
        Samples (observations) by number of tests (variables).
    n_permutations : int | 'all'
        Number of permutations. If n_permutations is 'all' all possible
        permutations are tested. It's the exact test, that
        can be untractable when the number of samples is big (e.g. > 20).
        If ``n_permutations >= 2 ** (n_samples - 1)`` (for two-tailed tests) or
        ``n_permutations >= 2 ** n_samples`` (for one-tailed tests) then the exact
        test is performed.
    tail : -1 | 0 | 1
        If tail is 1, the alternative hypothesis is that the
        mean of the data is greater than 0 (upper tailed test).  If tail is 0,
        the alternative hypothesis is that the mean of the data is different
        than 0 (two tailed test).  If tail is -1, the alternative hypothesis
        is that the mean of the data is less than 0 (lower tailed test).
    n_jobs : int | None
        The number of jobs to run in parallel. If ``-1``, it is set
        to the number of CPU cores. Requires the :mod:`joblib` package.
        ``None`` (default) is a marker for 'unset' that will be interpreted
        as ``n_jobs=1`` (sequential execution) unless the call is performed under
        a :class:`joblib:joblib.parallel_config` context manager that sets another
        value for ``n_jobs``.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.
    rng : None | int | instance of ~numpy.random.Generator | ~numpy.random.RandomState
        The random number generator (RNG). If ``None`` (default), a new
        :class:`numpy.random.Generator` seeded from entropy is used. Pass an int or
        a :class:`numpy.random.Generator` for reproducible results, or a legacy
        :class:`~numpy.random.RandomState` to control the random-number stream or
        for interoperability with third-party code such as scikit-learn that does
        not accept generators. An integer seed uses
        :func:`numpy.random.default_rng` and therefore produces a different stream
        than the same integer passed to a legacy ``random_state`` or ``seed``
        parameter.

        .. versionadded:: 1.13
    seed : None | int | instance of ~numpy.random.RandomState
        Supported for compatibility. New code should use ``rng``. If ``None``,
        NumPy's global :class:`~numpy.random.RandomState` is used.

    Returns
    -------
    T_obs : array of shape [n_tests]
        T-statistic observed for all variables.
    p_values : array of shape [n_tests]
        P-values for all the tests (a.k.a. variables).
    H0 : array of shape [n_permutations]
        T-statistic obtained by permutations and t-max trick for multiple
        comparison, i.e., the max of ``abs(T)`` (``tail=0``), the max of ``T``
        (``tail=1``), or the min of ``T`` (``tail=-1``) across tests.

    Notes
    -----
    If ``n_permutations >= 2 ** (n_samples - 1)`` (for two-tailed tests) or
    ``n_permutations >= 2 ** n_samples`` (for one-tailed tests),
    ``n_permutations``, ``seed``, and ``rng`` will be ignored since an exact
    test (full permutation test) will be performed.

    References
    ----------
    .. footbibliography::
    """
    from .cluster_level import _get_1samp_orders

    _check_if_nan(X, msg="in the data array for permutations testing")
    n_samples, n_tests = X.shape
    X2 = np.mean(X**2, axis=0)  # precompute moments
    mu0 = np.mean(X, axis=0)
    dof_scaling = sqrt(n_samples / (n_samples - 1.0))
    std0 = np.sqrt(X2 - mu0**2) * dof_scaling  # get std with var splitting
    T_obs = np.mean(X, axis=0) / (std0 / sqrt(n_samples))
    orders, _, extra = _get_1samp_orders(n_samples, n_permutations, tail, rng)
    perms = 2 * np.array(orders) - 1  # from 0, 1 -> 1, -1
    logger.info(f"Permuting {len(orders)} times{extra}...")
    parallel, my_extreme_stat, n_jobs = parallel_func(_extreme_stat, n_jobs)
    H0 = np.concatenate(
        parallel(
            my_extreme_stat(X, X2, p, dof_scaling, tail)
            for p in np.array_split(perms, n_jobs)
        )
    )
    H0 = np.sort(np.concatenate((H0, [_t_extreme(T_obs, tail)])))
    if tail == 0:
        p_values = (H0 >= np.abs(T_obs[:, np.newaxis])).mean(-1)
    elif tail == 1:
        p_values = (H0 >= T_obs[:, np.newaxis]).mean(-1)
    elif tail == -1:
        p_values = (H0 <= T_obs[:, np.newaxis]).mean(-1)
    return T_obs, p_values, H0


@_legacy_rng("random_state")
@fill_doc_static("rng", "random_state_rng")
def bootstrap_confidence_interval(
    arr,
    ci=0.95,
    n_bootstraps=2000,
    stat_fun="mean",
    *,
    rng=None,
    random_state=None,
):
    """Get confidence intervals from non-parametric bootstrap.

    Parameters
    ----------
    arr : ndarray, shape (n_samples, ...)
        The input data on which to calculate the confidence interval.
    ci : float
        Level of the confidence interval between 0 and 1.
    n_bootstraps : int
        Number of bootstraps.
    stat_fun : str | callable
        Can be "mean", "median", or a callable operating along ``axis=0``.
    rng : None | int | instance of ~numpy.random.Generator | ~numpy.random.RandomState
        The random number generator (RNG). If ``None`` (default), a new
        :class:`numpy.random.Generator` seeded from entropy is used. Pass an int or
        a :class:`numpy.random.Generator` for reproducible results, or a legacy
        :class:`~numpy.random.RandomState` to control the random-number stream or
        for interoperability with third-party code such as scikit-learn that does
        not accept generators. An integer seed uses
        :func:`numpy.random.default_rng` and therefore produces a different stream
        than the same integer passed to a legacy ``random_state`` or ``seed``
        parameter.

        .. versionadded:: 1.13
    random_state : None | int | instance of ~numpy.random.RandomState
        Supported for compatibility. New code should use ``rng``. If ``None``,
        NumPy's global :class:`~numpy.random.RandomState` is used.

    Returns
    -------
    cis : ndarray, shape (2, ...)
        Containing the lower boundary of the CI at ``cis[0, ...]`` and the
        upper boundary of the CI at ``cis[1, ...]``.
    """
    is_mean = stat_fun == "mean"
    if is_mean:

        def stat_fun(x):
            return x.mean(axis=0)

    elif stat_fun == "median":

        def stat_fun(x):
            return np.median(x, axis=0)

    elif not callable(stat_fun):
        raise ValueError("stat_fun must be 'mean', 'median' or callable.")
    n_trials = arr.shape[0]
    indices = np.arange(n_trials, dtype=int)  # BCA would be cool to have too
    boot_indices = rng.choice(indices, replace=True, size=(n_bootstraps, len(indices)))
    ci_percentiles = (((1 - ci) / 2) * 100, (1 - ((1 - ci) / 2)) * 100)
    if is_mean and arr.size > 0 and np.isfinite(arr).all():
        offsets = np.arange(n_bootstraps, dtype=np.intp)[:, np.newaxis] * n_trials
        weights = (
            np.bincount(
                (boot_indices + offsets).ravel(),
                minlength=n_bootstraps * n_trials,
            )
            .reshape(n_bootstraps, n_trials)
            .astype(np.float64)
            / n_trials
        )
        flat = arr.reshape(n_trials, -1)
        cis = np.empty((2, flat.shape[1]), dtype=np.float64)
        step = max(1, 2**22 // n_bootstraps)
        for start in range(0, flat.shape[1], step):
            stop = start + step
            # resamples along the last axis so np.percentile partitions contiguously
            means = flat[:, start:stop].T @ weights.T
            cis[:, start:stop] = np.percentile(means, ci_percentiles, axis=1)
        return cis.reshape(2, *arr.shape[1:])
    stat = np.array([stat_fun(arr[inds]) for inds in boot_indices])
    ci_low, ci_up = np.percentile(stat, ci_percentiles, axis=0)
    return np.array([ci_low, ci_up])


def _ci(arr, ci=0.95, method="bootstrap", n_bootstraps=2000, rng=None):
    """Calculate confidence interval. Aux function for plot_compare_evokeds."""
    if method == "bootstrap":
        return bootstrap_confidence_interval(
            arr, ci=ci, n_bootstraps=n_bootstraps, rng=rng
        )
    else:
        from .parametric import _parametric_ci

        return _parametric_ci(arr, ci=ci)
