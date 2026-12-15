import jax.numpy as jnp
import logging

from colibri.pdf_model import FixedPDFModel
from colibri.utils import lhapdf_grid_values, pdf_model_from_colibri_model

log = logging.getLogger(__name__)


def closure_test_pdf_grid(
    closure_test_pdf, FIT_XGRID, Q0=1.65, closure_test_model_settings={}
):
    """
    Computes the closure_test_pdf grid in the evolution basis.

    Parameters
    ----------
    closure_test_pdf: validphys.core.PDF or str
        PDF object or string colibri_model.

    FIT_XGRID: np.ndarray
        xgrid of the theory, computed by a production rule by taking
        the sorted union of the xgrids of the datasets entering the fit.

    Q0: float, default is 1.65

    Returns
    -------
    grid: jnp.array
        grid, is N_rep x N_fl x N_x
    """
    if isinstance(closure_test_pdf, str):
        pdf = closure_test_colibri_model_pdf(closure_test_model_settings, FIT_XGRID)
        # return the pdf by adding a dimension to simulate the number of replicas
        return jnp.array([pdf])
    return lhapdf_grid_values(closure_test_pdf, FIT_XGRID, Q0)


def closure_test_central_pdf_grid(closure_test_pdf_grid):
    """
    Returns the central replica of the closure test pdf grid.
    """
    return closure_test_pdf_grid[0]


def closure_test_colibri_model_pdf(closure_test_model_settings, FIT_XGRID):
    """
    Computes the closure test pdf grid from a colibri model.

    Parameters
    ----------
    closure_test_model_settings: dict
        Settings for the closure test model.

    FIT_XGRID: jnp.ndarray
        xgrid of the theory, computed by a production rule by taking
        the sorted union of the xgrids of the datasets entering the fit.

    Returns
    -------
    jnp.array
        The closure test pdf grid.
    """
    # Produce the pdf model
    pdf_model = pdf_model_from_colibri_model(closure_test_model_settings)

    # Compute the pdf grid
    params = _closure_model_params(pdf_model.param_names, closure_test_model_settings)
    return pdf_model.grid_values_func(FIT_XGRID)(params)


def _closure_model_params(names, settings):
    """Order fixed values by the names declared by the PDF or forward map."""
    values = settings.get("parameters", {})
    if set(values) != set(names):
        raise ValueError(
            "Closure parameter names do not match. "
            f"Missing: {sorted(set(names) - values.keys())}, "
            f"unexpected: {sorted(values.keys() - set(names))}"
        )
    return jnp.asarray([values[name] for name in names], dtype=float)


def closure_test_pdf_model(closure_test_pdf, Q0=1.65, closure_test_model_settings=None):
    """Build the generating PDF independently of the PDF used for fitting."""
    if isinstance(closure_test_pdf, str):
        return pdf_model_from_colibri_model(closure_test_model_settings or {})
    return FixedPDFModel(closure_test_pdf.name, Q0, member=0)


def closure_pdf_predictions(
    _pred_data, closure_test_central_pdf_grid, fast_kernel_arrays
):
    """Convolve the closure PDF with the FK tables in cut dataset order."""
    return _pred_data(closure_test_central_pdf_grid, fast_kernel_arrays)


def extra_params_closure_predictions(
    closure_test_forward_map,
    fast_kernel_arrays,
    closure_test_extra_params_settings,
    closure_test_model_settings=None,
):
    """Evaluate the selected map with fixed extra parameters before adding noise."""
    params = _closure_model_params(
        closure_test_forward_map.extra_param_names, closure_test_extra_params_settings
    )
    if closure_test_forward_map.n_pdf_params:
        pdf_params = _closure_model_params(
            closure_test_forward_map.pdf_param_names, closure_test_model_settings or {}
        )
        params = jnp.concatenate((pdf_params, params))
    predictions, _ = closure_test_forward_map(fast_kernel_arrays, params)
    return predictions
