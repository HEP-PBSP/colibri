import jax.numpy as jnp
import logging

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
    pdf_grid_func = pdf_model.grid_values_func(FIT_XGRID)
    # check that parameters keys are the same as pdf_model.param_names
    if set(closure_test_model_settings["parameters"].keys()) != set(
        pdf_model.param_names
    ):
        raise ValueError(
            "The provided parameters do not match the model's parameter names:\n"
            f"Provided: {list(closure_test_model_settings['parameters'].keys())}\n"
            f"Expected: {pdf_model.param_names}"
        )

    params = jnp.array(
        [closure_test_model_settings["parameters"][p] for p in pdf_model.param_names]
    )
    pdf_grid = pdf_grid_func(params)

    return pdf_grid


def closure_pdf_predictions(
    _pred_data, closure_test_central_pdf_grid, fast_kernel_arrays
):
    """Convolve the closure PDF with the FK tables in cut dataset order."""
    return _pred_data(closure_test_central_pdf_grid, fast_kernel_arrays)


def contaminated_closure_predictions(
    closure_test_forward_map, fast_kernel_arrays, closure_test_extra_params_setting
):
    """Evaluate the selected map with fixed extra parameters before adding noise."""
    values = closure_test_extra_params_setting
    names = closure_test_forward_map.extra_param_names
    missing = set(names) - values.keys()
    unknown = values.keys() - set(names)
    if missing or unknown:
        raise ValueError(
            f"Invalid closure_test_extra_params_setting: missing {sorted(missing)}, "
            f"unknown {sorted(unknown)}."
        )
    params = jnp.asarray([values[name] for name in names], dtype=float)
    predictions, _ = closure_test_forward_map(fast_kernel_arrays, params)
    return predictions
