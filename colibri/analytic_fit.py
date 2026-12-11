"""
colibri.analytic_fit.py

For a linear model, this module allows for an analytic Bayesian fit of the
model.

"""

import time

import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
import jax.lax.linalg as jlinalg
import numpy as np
import scipy.special as special

from colibri.core import AnalyticFit
from colibri.export_results import (
    write_replicas,
    export_bayes_results,
    plot_bayes_plots,
)
from colibri.bayes_prior import uniform_prior_bounds
from colibri.checks import check_pdf_model_is_linear
from colibri.utils import compute_determinants_of_principal_minors
from colibri.external_loglikelihood import load_external_loglikelihoods

import logging

log = logging.getLogger(__name__)


def analytic_evidence_uniform_prior(sol_covmat, sol_mean, max_logl, a_vec, b_vec):
    """
    Compute the log of the evidence for Gaussian likelihood and uniform prior.
    The implementation is based on the following paper: https://arxiv.org/pdf/2301.13783
    and consists in a small improvement of the Laplace approximation.

    Parameters
    ----------
    sol_covmat: jnp.ndarray
        Covariance matrix of the posterior (X^T Sigma^-1 X)^-1.

    sol_mean: jnp.ndarray
        Posterior mean vector.

    a_vec: np.ndarray
        Lower bounds of the Uniform prior.

    b_vec: np.ndarray
        Upper bounds of the Uniform prior.

    Returns
    -------
    tuple[float, float]
        The log evidence and the log Occam factor.
    """

    # Take into account change of variables of type (x - mu) -> x
    b_vec -= sol_mean
    a_vec -= sol_mean

    determinants = compute_determinants_of_principal_minors(sol_covmat)

    sqrt_det_ratios = np.sqrt(determinants[:-1] / determinants[1:])

    erf_arg_a = a_vec / np.sqrt(2) * sqrt_det_ratios
    erf_arg_b = b_vec / np.sqrt(2) * sqrt_det_ratios

    erf_a = special.erf(erf_arg_a)
    erf_b = special.erf(erf_arg_b)

    log_erf_terms = np.log(0.5 * (erf_b - erf_a)).sum()

    occam_factor_num = np.sqrt(jla.det(sol_covmat))
    occam_factor_denom = np.prod((b_vec - a_vec))

    log_occam_factor = np.log(occam_factor_num / occam_factor_denom)

    log_evidence = (
        max_logl
        + sol_covmat.shape[0] / 2 * np.log(2 * np.pi)
        + log_occam_factor
        + log_erf_terms
    )

    return log_evidence, log_occam_factor


def _external_loglike_function(forward_map, fast_kernel_arrays, external_loglikelihood):
    """Returns the sum of the external log-likelihood terms as a function of parameters."""

    def ext_loglike(params):
        preds, pdf = forward_map(fast_kernel_arrays, params)
        return sum(
            (e.compute_loglikelihood(pdf, preds) for e in external_loglikelihood),
            jnp.array(0.0),
        )

    return ext_loglike


def _quadratic_form(ext_loglike, n_params, seed=0, rtol=1e-6):
    """ """
    w0 = jnp.zeros(n_params)
    c = ext_loglike(w0)
    g = jax.grad(ext_loglike)(w0)
    H = jax.hessian(ext_loglike)(w0)

    w_test = jax.random.normal(jax.random.PRNGKey(seed), (n_params,))
    quad = c + g @ w_test + 0.5 * w_test @ H @ w_test
    exact = ext_loglike(w_test)
    if not jnp.allclose(
        quad, exact, rtol=rtol, atol=rtol * max(1.0, float(abs(exact)))
    ):
        raise ValueError(
            "The external likelihood is not quadratic in the parameters, so it "
            "cannot be included in an analytic fit. Use a blackjax or Monte "
            f"Carlo fit instead. (quadratic form: {quad}, exact: {exact})"
        )
    return c, g, H


def analytic_fit(
    central_covmat_index,
    forward_map,
    analytic_settings,
    prior_settings,
    fast_kernel_arrays,
    external_loglikelihood,
    FIT_XGRID,
    extra_prior_settings=None,
):
    """
    Analytic fits, for any *linear* PDF model.

    The assumption is that the model is linear with an intercept:
    T(w) = T(0) + X w.
    The linear problem to solve is through minimisation of the chi2:
    chi2 = (D - (T(0) + X w))^T Sigma^-1 (D - (T(0) + X w)) = (Y - X w)^T Sigma^-1 (Y - X w)
    with Y = D - T(0).

    Parameters
    ----------
    central_covmat_index: commondata_utils.CentralCovmatIndex
        dataclass containing central values and covariance matrix.

    forward_map: @jax.jit CompiledFunction
        Forward map function for the fit.

    analytic_settings: dict
        Settings for the analytic fit.

    prior_settings: PriorSettings
        Settings for the prior of the PDF parameters.

    fast_kernel_arrays: tuple
        Tuple containing the fast kernel arrays.

    extra_prior_settings: PriorSettings, optional
        Uniform prior of the extra parameters of the forward map.
    """
    if external_loglikelihood:
        external_loglikelihood = load_external_loglikelihoods(
            external_loglikelihood,
            available={
                "FIT_XGRID": FIT_XGRID,
            },
        )

    # Ensure that the PDF model is linear before running the fit.
    log.info("Checking that the PDF model is linear...")
    check_pdf_model_is_linear(forward_map, fast_kernel_arrays)

    log.warning("The prior is assumed to be flat in the parameters.")
    log.warning(
        "Assuming that the prior is wide enough to fully cover the gaussian likelihood."
    )

    parameters = forward_map.param_names

    # Precompute predictions for the basis of the model
    bases = jnp.identity(len(parameters))
    predictions = jnp.array(
        [forward_map(fast_kernel_arrays, basis)[0] for basis in bases]
    )
    intercept = forward_map(fast_kernel_arrays, jnp.zeros(len(parameters)))[0]

    # Construct the analytic solution
    central_values = central_covmat_index.central_values
    covmat = central_covmat_index.covmat

    # Solve chi2 analytically for the mean
    Y = central_values - intercept
    X = predictions.T - intercept[:, None]

    t0 = time.time()

    # Cholesky factorization: S = L L^T
    # upper False means that we want the lower triangular matrix L
    L = jla.cholesky(covmat, upper=False)

    # Whiten the problem: Y' = L^-1 Y, X' = L^-1 X
    Y_tilde = jlinalg.triangular_solve(L, Y, left_side=True, lower=True)
    X_tilde = jlinalg.triangular_solve(L, X, left_side=True, lower=True)

    ext_loglike = None
    if external_loglikelihood:
        log.info(
            "Including external likelihood term(s) in the analytic solution: %s",
            [type(e).__name__ for e in external_loglikelihood],
        )
        ext_loglike = _external_loglike_function(
            forward_map, fast_kernel_arrays, external_loglikelihood
        )
        _, g, H = _quadratic_form(ext_loglike, len(parameters))

        A = X_tilde.T @ X_tilde - H
        b = X_tilde.T @ Y_tilde + g
        if jnp.any(jla.eigh(A)[0] <= 0.0):
            raise ValueError(
                "X^T X - H is not positive definite: the external term does "
                "not make the problem well posed."
            )
        sol_covmat = jla.inv(A)
        sol_mean = sol_covmat @ b
    else:
        # original path, unchanged
        if jnp.any(jla.eigh(X_tilde.T @ X_tilde)[0] <= 0.0):
            raise ValueError(
                "The obtained covariance matrix for the analytic solution is not positive definite."
            )
        Q, R = jla.qr(X_tilde)
        sol_mean = jlinalg.triangular_solve(
            R, Q.T @ Y_tilde, left_side=True, lower=False
        )
        I_R = jnp.eye(R.shape[0])
        R_inv = jlinalg.triangular_solve(R, I_R, left_side=True, lower=False)
        sol_covmat = R_inv @ R_inv.T

    key = jax.random.PRNGKey(analytic_settings["sampling_seed"])

    # full samples with no cuts from the prior bounds
    full_samples = jax.random.multivariate_normal(
        key,
        sol_mean,
        sol_covmat,
        shape=(analytic_settings["full_sample_size"],),
    )

    # Compute the evidence
    # This is the log of the evidence, which is the log of the integral of the likelihood
    # over the prior. The prior is uniform with width prior_width.
    log.info("Computing the evidence...")

    # Bounds of the PDF parameters, from prior_settings
    n_pdf = forward_map.n_pdf_params
    if prior_settings.prior_distribution == "n_sigma_prior":
        nsigma = prior_settings.prior_distribution_specs["n_sigma_value"]

        log.info(f"Using +- {nsigma} sigma of covmat")
        diags = np.sqrt(np.diag(sol_covmat))

        prior_lower = (sol_mean - nsigma * diags)[:n_pdf]
        prior_upper = (sol_mean + nsigma * diags)[:n_pdf]

    elif prior_settings.prior_distribution == "custom_uniform_parameter_prior":
        log.info("Using custom uniform prior")
        prior_lower = jnp.array(prior_settings.prior_distribution_specs["lower_bounds"])
        prior_upper = jnp.array(prior_settings.prior_distribution_specs["upper_bounds"])

    elif prior_settings.prior_distribution == "min_max_prior":
        log.info("Using min-max prior")
        prior_lower = full_samples.min(axis=0)[:n_pdf]
        prior_upper = full_samples.max(axis=0)[:n_pdf]

    else:
        prior_lower, prior_upper = uniform_prior_bounds(
            forward_map.pdf_param_names, prior_settings.prior_distribution_specs
        )

    # Bounds of the extra parameters, from extra_prior_settings
    if forward_map.extra_param_names:
        if extra_prior_settings is None:
            raise ValueError(
                f"The forward map has extra parameters "
                f"{list(forward_map.extra_param_names)}: set their prior with "
                "extra_prior_settings (prior_distribution_specs with 'bounds' or "
                "'min_val' and 'max_val')."
            )
        extra_lower, extra_upper = uniform_prior_bounds(
            forward_map.extra_param_names,
            extra_prior_settings.prior_distribution_specs,
            settings_name="extra_prior_settings prior_distribution_specs",
        )
        prior_lower = jnp.concatenate([jnp.asarray(prior_lower), extra_lower])
        prior_upper = jnp.concatenate([jnp.asarray(prior_upper), extra_upper])

    prior_width = prior_upper - prior_lower

    # Check that the prior is wide enough
    if jnp.any(full_samples < prior_lower) or jnp.any(full_samples > prior_upper):
        log.error(
            "The prior is not wide enough to cover the posterior samples. Increase the prior width."
        )

    log.warning(f"Discarding samples outside the prior bounds.")

    # discard samples outside the prior
    full_samples = full_samples[
        (full_samples > prior_lower).all(axis=1)
        & (full_samples < prior_upper).all(axis=1)
    ]

    gaussian_integral = jnp.log(jnp.sqrt(jla.det(2 * jnp.pi * sol_covmat)))
    log_prior = jnp.log(1 / prior_width).sum()
    # Compute maximum log likelihood in the whitened basis
    min_chi2 = (Y_tilde - X_tilde @ sol_mean).T @ (Y_tilde - X_tilde @ sol_mean)
    # Compute the log likelihood
    max_logl = -0.5 * min_chi2

    if ext_loglike is not None:
        max_logl = max_logl + ext_loglike(sol_mean)

    logZ_laplace = gaussian_integral + max_logl + log_prior

    log.info(f"LogZ (Laplace approximation) = {logZ_laplace}")

    # computation of the evidence (analytic approximation)
    logZ_analytical, log_occam_factor = analytic_evidence_uniform_prior(
        sol_covmat, sol_mean, max_logl, prior_lower, prior_upper
    )

    log.info(f"LogZ (Analytic approximation) = {logZ_analytical}")
    log.info(f"Log Occam factor = {log_occam_factor}")
    log.info(f"Maximal log likelihood = {max_logl}")

    # Recompute minimum chi2
    if ext_loglike is None:
        min_chi2 = -2 * max_logl

    log.info(f"Minimum chi2 = {min_chi2}")

    BIC = min_chi2 + sol_covmat.shape[0] * np.log(covmat.shape[0])
    AIC = min_chi2 + 2 * sol_covmat.shape[0]

    # Compute average chi2 (in whitened basis)
    diffs = Y_tilde[:, None] - X_tilde @ full_samples.T
    avg_chi2 = jnp.mean(jnp.sum(diffs**2, axis=0))

    log.info(f"Average chi2 = {avg_chi2}")

    # Compute the Bayesian complexity
    Cb = avg_chi2 - min_chi2
    log.info(f"Bayesian complexity = {Cb}")

    # number of data points
    ndata = central_values.shape[0]

    # reduced chi2

    avg_chi2_red = avg_chi2 / ndata
    min_chi2_red = min_chi2 / ndata

    # Resample the posterior for PDF set
    samples = full_samples[: analytic_settings["n_posterior_samples"]]

    t1 = time.time()
    log.info("ANALYTIC SAMPLING RUNTIME: %f s" % (t1 - t0))

    return AnalyticFit(
        analytic_specs=analytic_settings,
        resampled_posterior=samples,
        param_names=parameters,
        full_posterior_samples=full_samples,
        ndata=ndata,
        bayesian_metrics={
            "bayes_complexity": Cb,
            "avg_chi2": avg_chi2,
            "avg_chi2_reduced": avg_chi2_red,
            "min_chi2": min_chi2,
            "min_chi2_reduced": min_chi2_red,
            "logZ_laplace": logZ_laplace,
            "logz": logZ_analytical,
            "log_occam_factor": log_occam_factor,
            "BIC": BIC,
            "AIC": AIC,
        },
    )


def run_analytic_fit(analytic_fit, analytic_settings, output_path, pdf_model, Q0):
    """
    Export the results of an analytic fit.

    Parameters
    ----------
    analytic_fit: AnalyticFit
        The results of the analytic fit.
    analytic_settings: dict
        Settings for the analytic fit.
    output_path: pathlib.PosixPath
        Path to the output folder.
    pdf_model: pdf_model.PDFModel
        The PDF model used in the fit.
    Q0: float
        The scale at which to export the PDFs.
    """

    export_bayes_results(analytic_fit, output_path, "analytic_result")

    if analytic_settings["sampler_plot"]:
        log.info("Plotting corner plot")
        plot_bayes_plots(analytic_fit, output_path, "analytic_logs")

    write_replicas(analytic_fit, output_path, pdf_model, Q0)
