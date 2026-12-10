"""
colibri.tests.test_monte_carlo_fit

Tests for the monte_carlo_fit module.
"""

import os
from unittest.mock import Mock, patch

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from colibri.monte_carlo_fit import MonteCarloFit, monte_carlo_fit, run_monte_carlo_fit
from colibri.tests.conftest import TEST_FORWARD_MAP_DIS, MOCK_EXTERNAL_LOGLIKELIHOOD
from colibri.data_batch import data_batches
from colibri.likelihood import LogLikelihood

N_PARAMS = len(TEST_FORWARD_MAP_DIS.param_names)


class MockOptimizerProvider:

    @staticmethod
    def init(parameters):
        return jnp.array([0.0 for _ in range(N_PARAMS)])

    @staticmethod
    def update(grads, opt_state, params):
        return jnp.array([0.0 for _ in range(N_PARAMS)]), opt_state


class MockEarlyStopper:
    def __init__(self):
        self.should_stop = False

    def update(self, epoch_val_loss):
        self.should_stop = epoch_val_loss < 0.1  # Mock early stopping criteria
        return self


class MockLikelihood:
    def __init__(self, ndata):
        self.ndata = ndata

    def __call__(self, *args, **kwargs):
        return 0.0

    def loss_and_pos_pass(self, params):
        return self(params), True


@pytest.mark.parametrize("split", [False, True])
def test_standard_likelihood_reuses_validation_positivity(split):
    shared = dict(
        pdf_model=None,
        forward_map=lambda arrays, p: (jnp.array([p[0], p[0]]), p),
        fast_kernel_arrays=(),
        positivity_fast_kernel_arrays=(),
        penalty_posdata=lambda pdf, alpha, weight, arrays: jnp.maximum(-pdf, 0),
        positivity_penalty_settings={
            "positivity_penalty": True,
            "alpha": 1e-7,
            "lambda_positivity": 1.0,
        },
        integrability_penalty=lambda pdf: jnp.array([0.0]),
        external_loglikelihoods=MOCK_EXTERNAL_LOGLIKELIHOOD,
    )

    def make_like(index):
        return LogLikelihood(
            central_covmat_index=Mock(
                central_values=jnp.array([1.0]),
                covmat=jnp.eye(1),
                central_values_idx=jnp.array([index]),
            ),
            **shared,
        )

    training = make_like(0)
    validation = make_like(1) if split else training
    # The historical standalone check must no longer be evaluated.
    with patch.object(
        training, "get_pos_pass", side_effect=AssertionError("duplicate check")
    ):
        result = monte_carlo_fit(
            mc_log_likelihood=(training, validation),
            initial_parameters=np.ones(N_PARAMS),
            optimizer_provider=MockOptimizerProvider(),
            early_stopper=MockEarlyStopper(),
            max_epochs=3,
            data_batches=data_batches(jnp.arange(1), 1),
        )
    assert result.monte_carlo_specs["best_epoch_specs"]["epoch"] == 0


@pytest.mark.parametrize("split", [False, True])
def test_monte_carlo_fit_runs_without_errors(split):
    # Provide necessary inputs for the function
    training_indices = jnp.arange(100)
    data_batch = data_batches(training_indices, 100)
    training = MockLikelihood(100)
    validation = MockLikelihood(50) if split else training

    result = monte_carlo_fit(
        mc_log_likelihood=(training, validation),
        initial_parameters=np.zeros((N_PARAMS,)),
        optimizer_provider=MockOptimizerProvider(),
        early_stopper=MockEarlyStopper(),
        max_epochs=100,
        data_batches=data_batch,
    )

    # Assert that the function returns an instance of MonteCarloFit
    assert isinstance(result, MonteCarloFit)
    assert result.monte_carlo_specs["max_epochs"] == 100
    assert result.monte_carlo_specs["batch_size"] == 100
    assert result.monte_carlo_specs["batch_seed"] == 1
    assert result.monte_carlo_specs["best_epoch_specs"]["ndat_train"] == 100

    assert_allclose(result.optimized_parameters, jnp.array([0.0, 0.0]))
    assert_allclose(result.training_loss, jnp.array([0.0]))
    assert_allclose(result.validation_loss, jnp.array([0.0]))


@patch("colibri.monte_carlo_fit.write_exportgrid_mc")
def test_run_monte_carlo_fit(mock_write_exportgrid, tmp_path):

    # add side effect to the mock function to create dir
    def create_directory_side_effect(*args, **kwargs):
        os.makedirs(os.path.join(tmp_path, "fit_replicas/replica_1"), exist_ok=True)

    # Assign the side effect function to the mock object
    mock_write_exportgrid.side_effect = create_directory_side_effect

    # Define mock ultranest fit
    mock_monte_carlo_fit = Mock()
    mock_monte_carlo_fit.monte_carlo_specs = {
        "best_epoch_specs": {
            "epoch": 1,
            "best_parameters": 2,
            "best_val_loss": 3,
            "best_train_loss": 4,
            "ndat_train": 100,
        }
    }
    mock_monte_carlo_fit.training_loss = jnp.array([0.1, 0.2, 0.3])
    mock_monte_carlo_fit.validation_loss = jnp.array([0.2, 0.3, 0.4])
    mock_monte_carlo_fit.optimized_parameters = jnp.array([0.0, 0.0])

    # Run the run_monte_carlo_fit function
    output_path = str(tmp_path)

    run_monte_carlo_fit(
        mock_monte_carlo_fit,
        TEST_FORWARD_MAP_DIS,
        output_path,
        replica_index=1,
        Q0=1.65,
    )

    # Check if the write_exportgrid function was called once as expected
    assert mock_write_exportgrid.call_count == 1

    # Assertions - check if files are created in the output path
    assert (tmp_path / "fit_replicas/replica_1/mc_loss.csv").exists()
    assert (tmp_path / "fit_replicas/replica_1/mc_result_replica_1.csv").exists()
    assert (tmp_path / "fit_replicas/replica_1/best_epoch_specs.csv").exists()
