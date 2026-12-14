"""
colibri.commondata_utils.py

Module containing commondata and central covmat index functions.
"""

import pandas as pd

import jax
import jax.numpy as jnp

from colibri.core import CentralCovmatIndex


def experimental_commondata_tuple(data):
    """
    Returns a tuple (validphys nodes should be immutable)
    of commondata instances with experimental central values.

    Parameters
    ----------
    data: validphys.core.DataGroupSpec

    Returns
    -------
    tuple
        Tuple of nnpdf_data.coredata.CommonData instances.
    """
    return tuple(data.load_commondata_instance())


def level_0_commondata_tuple(
    data, experimental_commondata_tuple, closure_test_predictions
):
    """Replace experimental central values with noiseless predictions in dataset order."""
    predictions = closure_test_predictions
    if predictions.shape != (sum(cd.ndata for cd in experimental_commondata_tuple),):
        raise ValueError("Closure predictions do not match the number of data points.")

    fake_data = []
    offset = 0
    for cd, ds in zip(experimental_commondata_tuple, data.datasets, strict=True):
        if cd.setname != ds.name:
            raise RuntimeError(f"commondata {cd} does not correspond to dataset {ds}")
        end = offset + cd.ndata
        fake_data.append(cd.with_central_value(predictions[offset:end]))
        offset = end
    return tuple(fake_data)


def level_1_commondata_tuple(
    level_0_commondata_tuple,
    general_covariance_matrix,
    level_1_seed=123456,
):
    """
    Returns a tuple (validphys nodes should be immutable)
    of level 1 commondata instances.
    Noise is added to the level_0_commondata_tuple central values
    according to a multivariate Gaussian with covariance general_covariance_matrix

    Parameters
    ----------
    level_0_commondata_tuple: tuple of nnpdf_data.coredata.CommonData instances
        A tuple of level_0 closure test data.

    general_covariance_matrix: jnp.ndarray
        The covariance matrix used for data generation.

    level_1_seed: int
        The random seed from which the level_1 data is drawn.

    Returns
    -------
    tuple
        Tuple of nnpdf_data.coredata.CommonData instances.
    """

    # First, construct a jax array from the level_0_commondata_tuple
    central_values = jnp.array(
        pd.concat([cd.central_values for cd in level_0_commondata_tuple], axis=0)
    )

    # Now, sample from the multivariate Gaussian with central values central_values
    # and general_covariance_matrix. This produces the
    # level_1 data.
    rng = jax.random.PRNGKey(level_1_seed)
    sample = jax.random.multivariate_normal(
        rng, central_values, general_covariance_matrix
    )

    # Now, reconstruct the commondata tuple, by modifying the original commondata
    # tuple's central values.
    sample_list = []
    for cd in level_0_commondata_tuple:
        sample_list.append(cd.with_central_value(sample[: cd.ndata]))
        sample = sample[cd.ndata :]

    return tuple(sample_list)


def central_covmat_index(commondata_tuple, general_covariance_matrix):
    """
    Given a commondata_tuple and a general_covariance_matrix, generated
    according to respective explicit node in config.py, store
    relevant data into CentralCovmatIndex dataclass.

    Parameters
    ----------
    commondata_tuple: tuple
        tuple of commondata instances, is generated as explicit node
        (see config.produce_commondata_tuple) and accordingly to the
        specified options.

    general_covariance_matrix: jnp.ndarray
        covariance matrix, is generated as explicit node
        (see config.general_covariance_matrix) can be either experimental
        or t0 covariance matrix depending on whether `use_t0_covmat` is
        True or False

    Returns
    -------
    CentralCovmatIndex
        Dataclass containing central values, covariance matrix and
        index of central values.
    """
    central_values = jnp.array(
        pd.concat([cd.central_values for cd in commondata_tuple], axis=0)
    )
    central_values_idx = jnp.arange(central_values.shape[0])

    return CentralCovmatIndex(
        central_values=central_values,
        central_values_idx=central_values_idx,
        covmat=general_covariance_matrix,
    )
