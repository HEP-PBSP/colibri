"""Test the configuration module."""

import shutil
import unittest
import unittest.mock as mock
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import pytest
import numpy as np
import reportengine
from reportengine.configparser import ConfigError

from colibri.config import Environment, EnvironmentError_, colibriConfig
from colibri import covmats as colibri_covmats
from colibri.tests.conftest import TEST_PRIOR_SETTINGS_UNIFORM

BASE_CONFIG = colibriConfig({})


def test_parse_blackjax_settings_defaults(tmp_path):
    assert BASE_CONFIG.parse_blackjax_settings({"algorithm": "nuts"}, tmp_path) == {
        "algorithm": "nuts",
        "blackjax_seed": 0,
        "posterior_resampling_seed": 123456,
        "num_chains": 4,
        "num_warmup": 1000,
        "num_samples": 2000,
        "target_acceptance_rate": 0.8,
        "max_num_doublings": 10,
        "n_posterior_samples": 1000,
        "sampler_plot": True,
        "log_dir": str(tmp_path / "blackjax_logs"),
    }


def test_parse_blackjax_settings_overrides_and_unknown_key(tmp_path, caplog):
    settings = {
        "algorithm": "nuts",
        "blackjax_seed": 42,
        "posterior_resampling_seed": 123456,
        "num_chains": 2,
        "num_warmup": 20,
        "num_samples": 10,
        "target_acceptance_rate": 0.9,
        "max_num_doublings": 8,
        "n_posterior_samples": 5,
        "sampler_plot": False,
        "log_dir": tmp_path / "custom_logs",
    }
    with caplog.at_level("WARNING", logger="colibri.config"):
        result = BASE_CONFIG.parse_blackjax_settings(
            {**settings, "unknown_key": "ignored"}, tmp_path
        )

    assert result == {**settings, "log_dir": str(settings["log_dir"])}
    assert "Key 'unknown_key' in blackjax_settings not known" in caplog.text


@pytest.mark.parametrize("settings", [None, [], "nuts"])
def test_parse_blackjax_settings_requires_mapping(tmp_path, settings):
    with pytest.raises(ConfigError, match="blackjax_settings must be a mapping"):
        BASE_CONFIG.parse_blackjax_settings(settings, tmp_path)


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"num_chains": 1}, "num_chains must be at least two"),
        ({"log_dir": 123}, "log_dir must be a filesystem path"),
        ({"log_dir": ""}, "log_dir cannot be empty"),
    ],
)
def test_parse_blackjax_settings_rejects_invalid_values(tmp_path, settings, message):
    with pytest.raises(ConfigError, match=message):
        BASE_CONFIG.parse_blackjax_settings({"algorithm": "nuts", **settings}, tmp_path)


def test_float32_precision_enabled():
    with mock.patch("colibri.config.jax") as mock_jax:
        env = Environment(float32=True)
        assert env.float32
        mock_jax.config.update.assert_called_once_with("jax_enable_x64", False)


def test_float64_precision_enabled():
    with mock.patch("colibri.config.jax") as mock_jax:
        env = Environment(float32=False)
        assert not env.float32
        mock_jax.config.update.assert_called_once_with("jax_enable_x64", True)


def test_ns_dump_description():
    description = Environment.ns_dump_description()
    assert "replica_index" in description
    assert "trval_index" in description


@patch("hashlib.md5")
@patch("builtins.open", new_callable=mock_open)
@patch("colibri.config.shutil.copy2")
def test_init_output(mock_copy2, mock_open, mock_md5, tmp_path):
    env = Environment()
    env.output_path = tmp_path
    env.config_yml = Path(tmp_path / "config.yml")

    # Mock the md5 hash calculation
    mock_md5.return_value.hexdigest.return_value = "fake_md5_hash"

    env.init_output()

    # Check that the output directory was created
    assert env.output_path.exists()
    assert env.output_path.is_dir()

    # Check that input_folder was created
    assert (env.output_path / "input").exists()

    # Check that the config files were copied
    mock_copy2.assert_any_call(env.config_yml, env.output_path / "filter.yml")
    mock_copy2.assert_any_call(env.config_yml, env.output_path / "input/runcard.yaml")

    # Check if md5 hash is generated and stored
    mock_open().write.assert_called_once_with("fake_md5_hash")


def test_init_output_creates_directory(tmp_path):
    env = Environment()
    env.output_path = tmp_path / "new_fit"
    env.config_yml = None

    env.init_output()

    for name in ("input", "figures", "tables"):
        assert (env.output_path / name).is_dir()


def test_init_output_reports_directory_error(tmp_path):
    env = Environment()
    env.output_path = tmp_path / "missing_parent" / "fit"

    with pytest.raises(EnvironmentError_) as error:
        env.init_output()

    assert isinstance(error.value.__cause__, OSError)


def test_init_output_tolerates_same_config_file(tmp_path):
    env = Environment()
    env.output_path = tmp_path
    env.config_yml = tmp_path / "filter.yml"
    env.config_yml.write_text("actions: []\n")

    with patch("colibri.config.shutil.copy2", side_effect=shutil.SameFileError):
        env.init_output()

    expected = "9607233f29eb14d7b35dc9e4c35dacc4"
    assert (tmp_path / "md5").read_text() == expected


def test_produce_q0_uses_first_fktable():
    data = SimpleNamespace(datasets=[SimpleNamespace(fkspecs=["first", "second"])])
    with patch(
        "colibri.config.load_fktable", return_value=SimpleNamespace(Q0="1.65")
    ) as load:
        assert BASE_CONFIG.produce_Q0(data) == 1.65
    load.assert_called_once_with("first")


@pytest.mark.parametrize("source", ["data", "positivity", "both"])
def test_produce_fit_xgrid_merges_and_sorts_points(source):
    tables = {
        "first": SimpleNamespace(xgrid=[0.3, 0.1]),
        "second": SimpleNamespace(xgrid=[0.2, 0.3]),
        "positive": SimpleNamespace(xgrid=[0.4, 0.2]),
    }
    data = SimpleNamespace(datasets=[SimpleNamespace(fkspecs=["first", "second"])])
    positivity = [SimpleNamespace(fkspecs=["positive"])]

    with patch("colibri.config.load_fktable", side_effect=tables.__getitem__):
        result = BASE_CONFIG.produce_FIT_XGRID(
            data=data if source != "positivity" else None,
            posdatasets=positivity if source != "data" else None,
        )

    expected = {
        "data": [0.1, 0.2, 0.3],
        "positivity": [0.2, 0.4],
        "both": [0.1, 0.2, 0.3, 0.4],
    }
    np.testing.assert_allclose(result, expected[source])


@pytest.mark.parametrize("use_t0", [False, True])
def test_produce_general_covariance_matrix_selects_provider(use_t0):
    expected = (
        colibri_covmats.dataset_inputs_t0_covmat_from_systematics
        if use_t0
        else colibri_covmats.dataset_inputs_covmat_from_systematics
    )
    assert BASE_CONFIG.produce_general_covariance_matrix(use_t0).value is expected


def test_parse_closure_test_pdf_delegates_to_pdf_parser():
    with patch.object(
        BASE_CONFIG, "parse_pdf", return_value=mock.sentinel.pdf
    ) as parse:
        assert BASE_CONFIG.parse_closure_test_pdf("example_pdf") is mock.sentinel.pdf
    parse.assert_called_once_with("example_pdf")


@pytest.mark.parametrize(
    "flavours,expected", [(None, None), ([], []), (["T8", "T3", "T8"], [10, 9, 10])]
)
def test_produce_flavour_indices_preserves_order(flavours, expected):
    assert BASE_CONFIG.produce_flavour_indices(flavours) == expected


def test_produce_flavour_indices_rejects_unknown_flavour():
    with pytest.raises(KeyError, match="flavour unknown not found"):
        BASE_CONFIG.produce_flavour_indices(["unknown"])


@patch("colibri.config.log.warning")
def test_parse_prior_settings(mock_warning):
    # Define the settings input
    settings1 = {
        "prior_distribution": "uniform_parameter_prior",
        "unknown_key": "should_warn",
    }

    # Call the method
    result1 = BASE_CONFIG.parse_prior_settings(settings1)

    # Assert the result is as expected
    expected1 = TEST_PRIOR_SETTINGS_UNIFORM
    assert result1 == expected1

    # Check that the warning was called for the unknown key
    assert len(mock_warning.mock_calls) == 2

    # check that error is raised
    settings2 = {
        "prior_distribution": "prior_from_gauss_posterior",
    }
    with unittest.TestCase.assertRaises(unittest.TestCase(), ConfigError):
        BASE_CONFIG.parse_prior_settings(settings2)


@patch("colibri.config.log.warning")
def test_parse_analytic_settings(mock_warning):
    # Define the settings input
    settings = {
        "sampling_seed": 42,
        "n_posterior_samples": 500,
        "full_sample_size": 2000,
        "unknown_key": "should_warn",
        "sampler_plot": False,
    }

    # Call the method
    result = BASE_CONFIG.parse_analytic_settings(settings)

    # Assert the result is as expected
    expected = {
        "sampling_seed": 42,
        "n_posterior_samples": 500,
        "full_sample_size": 2000,
        "sampler_plot": False,
    }
    assert result == expected

    # Check that the warning was called for the unknown key
    mock_warning.assert_called_once()
    args, _ = mock_warning.call_args
    assert isinstance(args[0], ConfigError)


def test_parse_analytic_settings_defaults():
    # Define the settings input with no values to test defaults
    settings = {}

    # Call the method
    result = BASE_CONFIG.parse_analytic_settings(settings)

    # Assert the result is as expected with default values
    expected = {
        "sampling_seed": 123456,
        "n_posterior_samples": 100,
        "full_sample_size": 1000,
        "sampler_plot": True,
    }
    assert result == expected


@patch("colibri.config.log.warning")
def test_parse_optimizer_settings(mock_warning):

    settings = {
        "clipnorm": 6.3e-6,
        "optimizer": "adam",
        "optimizer_hyperparams": {"learning_rate": 0.001},
        "scheduler": {
            "name": "linear_schedule",
            "params": {"end_value": 1e-6, "init_value": 1e-3},
        },
        "unknown_key": "some_value",  # This should trigger the warning
        "another_unknown": "value",  # This should also trigger a warning
    }

    # Call the method
    result = BASE_CONFIG.parse_optimizer_settings(settings)

    # Assert the result is as expected (unknown keys should be filtered out)
    expected = {
        "clipnorm": 6.3e-6,
        "optimizer": "adam",
        "optimizer_hyperparams": {"learning_rate": 0.001},
        "scheduler": {
            "name": "linear_schedule",
            "params": {"end_value": 1e-6, "init_value": 1e-3},
        },
    }

    print("Testing optimizer settings parsing...")
    assert result == expected

    # Assert that the warning was called twice (once for each unknown key)
    assert mock_warning.call_count == 2

    # Check that both unknown keys triggered warnings
    warning_messages = [
        str(call_args[0][0]) for call_args in mock_warning.call_args_list
    ]

    assert any(
        "Key 'unknown_key' in optimizer_settings not known." in msg
        for msg in warning_messages
    )
    assert any(
        "Key 'another_unknown' in optimizer_settings not known." in msg
        for msg in warning_messages
    )


@patch("colibri.config.os.path.exists")
@patch("colibri.config.log.warning")
@patch("colibri.config.log.info")
def test_parse_ultranest_settings(mock_info, mock_warning, mock_exists, tmp_path):
    # Test known key settings
    settings = {
        "n_posterior_samples": 500,
        "posterior_resampling_seed": 78910,
        "ReactiveNS_settings": {
            "log_dir": str(tmp_path / "mock_log_dir"),
            "resume": True,
            "vectorized": True,
        },
        "ultranest_seed": 654321,
        "sampler_plot": False,
        "popstepsampler": True,
    }

    # Mock the existence of the log directory
    mock_exists.return_value = True

    # Call the function
    ultranest_settings = BASE_CONFIG.parse_ultranest_settings(settings, tmp_path)

    # Check that the settings were parsed correctly
    expected_settings = {
        "n_posterior_samples": 500,
        "posterior_resampling_seed": 78910,
        "ReactiveNS_settings": {
            "log_dir": str(tmp_path / "mock_log_dir"),
            "resume": True,
            "vectorized": True,
        },
        "Run_settings": {},
        "SliceSampler_settings": {},
        "ultranest_seed": 654321,
        "sampler_plot": False,
        "popstepsampler": True,
    }

    assert ultranest_settings == expected_settings
    assert mock_info.called


@patch("colibri.config.os.path.exists")
@patch("colibri.config.log.warning")
def test_parse_ultranest_settings_with_unknown_keys(
    mock_warning, mock_exists, tmp_path
):
    # Test with unknown keys in settings
    settings = {
        "unknown_key": "value",
        "n_posterior_samples": 500,
        "posterior_resampling_seed": 78910,
    }

    # Mock the existence of the log directory
    mock_exists.return_value = False

    # Call the function
    ultranest_settings = BASE_CONFIG.parse_ultranest_settings(settings, tmp_path)

    # Check that the settings were parsed correctly
    expected_settings = {
        "n_posterior_samples": 500,
        "posterior_resampling_seed": 78910,
        "ReactiveNS_settings": {
            "log_dir": str(tmp_path / "ultranest_logs"),
            "resume": "overwrite",
            "vectorized": False,
        },
        "Run_settings": {},
        "SliceSampler_settings": {},
        "ultranest_seed": 123456,
        "sampler_plot": True,
        "popstepsampler": False,
    }

    assert ultranest_settings == expected_settings
    assert mock_warning.called


@patch("colibri.config.os.path.exists")
@patch("colibri.config.log.info")
def test_parse_ultranest_settings_with_missing_log_dir(
    mock_info, mock_exists, tmp_path
):
    # Test missing log directory
    settings = {
        "ReactiveNS_settings": {
            "log_dir": str(tmp_path / "mock_log_dir"),
            "resume": True,
        },
    }

    # Mock the existence of the log directory to False
    mock_exists.return_value = False

    with unittest.TestCase.assertRaises(unittest.TestCase(), FileNotFoundError):
        BASE_CONFIG.parse_ultranest_settings(settings, tmp_path)


def test_parse_ultranest_settings_with_defaults(tmp_path):
    # Test default settings
    settings = {}

    # Call the function
    ultranest_settings = BASE_CONFIG.parse_ultranest_settings(settings, tmp_path)

    # Check that the settings were parsed correctly
    expected_settings = {
        "n_posterior_samples": 1000,
        "posterior_resampling_seed": 123456,
        "ReactiveNS_settings": {
            "log_dir": str(tmp_path / "ultranest_logs"),
            "resume": "overwrite",
            "vectorized": False,
        },
        "Run_settings": {},
        "SliceSampler_settings": {},
        "ultranest_seed": 123456,
        "sampler_plot": True,
        "popstepsampler": False,
    }

    assert ultranest_settings == expected_settings


def test_parse_positivity_penalty_settings_defaults():
    """
    Test that the correct defaults are returned by positivity penalty
    parser.
    """
    # Test default settings
    settings = {}

    # Call the function
    pos_settings = BASE_CONFIG.parse_positivity_penalty_settings(settings)

    # Check that the settings were parsed correctly
    expected_settings = {
        "positivity_penalty": False,
        "alpha": 1e-7,
        "lambda_positivity": 3000,
    }

    assert pos_settings == expected_settings


@patch("colibri.config.log.warning")
def test_parse_positivity_penalty_settings(mock_warning):
    """
    Test that the inputs are parsed as expected by positivity penalty
    settings parser.
    """
    # Test default settings
    settings = {
        "unknown_key": 1,
        "positivity_penalty": True,
        "alpha": 1e-7,
        "lambda_positivity": 10000,
    }

    # Call the function
    pos_settings = BASE_CONFIG.parse_positivity_penalty_settings(settings)

    # Check that the settings were parsed correctly
    expected_settings = {
        "positivity_penalty": True,
        "alpha": 1e-7,
        "lambda_positivity": 10000,
    }

    assert pos_settings == expected_settings
    assert mock_warning.called


def test_parse_integrability_settings_valid():
    """Test with valid settings."""
    settings = {
        "integrability": True,
        "integrability_specs": {
            "lambda_integrability": 50,
            "evolution_flavours": ["V", "T8"],
        },
    }

    result = BASE_CONFIG.parse_integrability_settings(settings)

    assert result.integrability == True
    assert result.integrability_specs["lambda_integrability"] == 50
    assert result.integrability_specs["evolution_flavours"] == [3, 10]  # Translated IDs


def test_parse_integrability_settings_default_values():
    """Test with missing optional settings to check defaults."""
    settings = {
        "integrability": True,
    }

    result = BASE_CONFIG.parse_integrability_settings(settings)

    assert result.integrability == True
    assert result.integrability_specs["lambda_integrability"] == 100
    assert result.integrability_specs["evolution_flavours"] == [9, 10]  # Defaults


def test_parse_integrability_settings_unknown_key():
    """Test with an unknown key in the settings."""
    settings = {
        "integrability": True,
        "unknown_key": "some_value",
    }

    with pytest.raises(
        ConfigError, match="Key 'unknown_key' in integrability_settings not known."
    ):
        BASE_CONFIG.parse_integrability_settings(settings)


def test_parse_integrability_settings_invalid_evolution_flavours():
    """Test with an invalid evolution_flavours value."""
    settings = {
        "integrability": True,
        "integrability_specs": {
            "lambda_integrability": 50,
            "evolution_flavours": ["Invalid"],
        },
    }

    with pytest.raises(
        ConfigError, match="evolution_flavours ids can only be taken from"
    ):
        BASE_CONFIG.parse_integrability_settings(settings)


def test_parse_integrability_settings_empty():
    """Test with empty settings."""
    settings = {}

    result = BASE_CONFIG.parse_integrability_settings(settings)

    assert result.integrability == False
    assert result.integrability_specs == {
        "lambda_integrability": 100,
        "evolution_flavours": [9, 10],
        "integrability_xgrid": [2.00000000e-07],
    }  # Default


def test_produce_penalty_settings_fallbacks_switch_penalties_off():
    """
    The production rules used when the runcard has no penalty settings
    return the parser defaults, i.e. both penalties switched off.
    """
    pos_settings = BASE_CONFIG.produce_positivity_penalty_settings()
    assert pos_settings == BASE_CONFIG.parse_positivity_penalty_settings({})
    assert pos_settings["positivity_penalty"] is False

    integ_settings = BASE_CONFIG.produce_integrability_settings()
    assert integ_settings == BASE_CONFIG.parse_integrability_settings({})
    assert integ_settings.integrability is False


def test_produce_posdatasets_is_optional():
    """
    No `positivity` key gives no positivity datasets, while a `positivity`
    key is handled as in validphys.
    """
    assert BASE_CONFIG.produce_posdatasets() == []

    posdatasets = ["posdataset"]
    assert BASE_CONFIG.produce_posdatasets({"posdatasets": posdatasets}) == posdatasets

    with pytest.raises(ConfigError, match="Failed to get 'posdatasets'"):
        BASE_CONFIG.produce_posdatasets({})


def test_penalty_settings_resolve_with_and_without_runcard_keys():
    """
    Through the reportengine graph, the penalty settings resolve to the
    fallbacks when the keys are absent and to the runcard values otherwise.
    """
    from colibri.api import API

    assert API.positivity_penalty_settings()["positivity_penalty"] is False
    assert API.integrability_settings().integrability is False
    assert API.posdatasets() == []

    pos_settings = API.positivity_penalty_settings(
        positivity_penalty_settings={"positivity_penalty": True}
    )
    assert pos_settings["positivity_penalty"] is True

    integ_settings = API.integrability_settings(
        integrability_settings={"integrability": True}
    )
    assert integ_settings.integrability is True


def test_parse_closure_test_pdf_colibri_model():
    # test for colibri_model input
    closure_test_pdf = "colibri_model"
    assert BASE_CONFIG.parse_closure_test_pdf(closure_test_pdf) == "colibri_model"


def test_produce_commondata_tuple():
    """
    Tests that the production rule (explicit node) produce_commondata_tuple
    behaves as expected by always returning a reportengine explicit node.

    NOTE: specific tests for the functions returned by this explicit node
    can be found in the test_commondata_utils.py file.
    """
    # test default behaviour
    closure_test_level = False
    explicit_node_exp = BASE_CONFIG.produce_commondata_tuple(closure_test_level)
    assert type(explicit_node_exp) == reportengine.configparser.ExplicitNode

    # test closure test levels
    closure_test_level = 0
    explicit_node_0 = BASE_CONFIG.produce_commondata_tuple(closure_test_level)
    assert type(explicit_node_0) == reportengine.configparser.ExplicitNode

    closure_test_level = 1
    explicit_node_1 = BASE_CONFIG.produce_commondata_tuple(closure_test_level)
    assert type(explicit_node_1) == reportengine.configparser.ExplicitNode

    # test that ConfigError is raised when an invalid value for closure_test_level is passed
    closure_test_level = 2
    with pytest.raises(ConfigError):
        BASE_CONFIG.produce_commondata_tuple(closure_test_level)

    # test that use_fitcommondata still returns an explicit node for experimental data
    explicit_node_fit = BASE_CONFIG.produce_commondata_tuple(
        False, use_fitcommondata=True
    )
    assert type(explicit_node_fit) == reportengine.configparser.ExplicitNode

    # test that ConfigError is raised when use_fitcommondata is combined with a closure test
    for closure_test_level in (0, 1):
        with pytest.raises(ConfigError):
            BASE_CONFIG.produce_commondata_tuple(
                closure_test_level, use_fitcommondata=True
            )


@patch("colibri.config.Config.produce_dataset")
def test_produce_dataset_use_fitcommondata(mock_produce_dataset, tmp_path):
    """
    Tests that produce_dataset raises a ConfigError when use_fitcommondata is True
    and the fit has no data for the dataset, and otherwise defers to validphys.
    """
    dataset_input = mock.Mock()
    dataset_input.name = "TEST_DATASET"
    fit = mock.Mock()
    fit.name = "test_fit"
    fit.path = tmp_path
    kwargs = dict(dataset_input=dataset_input, theoryid=mock.Mock(), cuts=mock.Mock())

    # fit has no data for the dataset
    with pytest.raises(ConfigError, match="No fit data found for TEST_DATASET"):
        BASE_CONFIG.produce_dataset(**kwargs, use_fitcommondata=True, fit=fit)
    mock_produce_dataset.assert_not_called()

    # fit has data for the dataset
    data_dir = tmp_path / "filter" / "TEST_DATASET"
    data_dir.mkdir(parents=True)
    (data_dir / "filtered_data_TEST_DATASET.yaml").touch()

    dataset = BASE_CONFIG.produce_dataset(**kwargs, use_fitcommondata=True, fit=fit)
    assert dataset == mock_produce_dataset.return_value
    mock_produce_dataset.assert_called_once_with(
        **kwargs, use_fitcommondata=True, fit=fit, check_plotting=False
    )

    # without use_fitcommondata the fit folder is not checked
    fit.path = tmp_path / "missing"
    BASE_CONFIG.produce_dataset(**kwargs, fit=fit)
    assert mock_produce_dataset.call_count == 2


# -----------------------------
# parse_hessian_settings tests
# -----------------------------


def test_parse_hessian_settings_defaults():
    res = BASE_CONFIG.parse_hessian_settings({})
    assert res == {
        "tolerance": 1.0,
        "iter_init": 1,
        "n_eigvec": 20,
        "grad_tol": 1e-6,
        "min_hessian_eigval": 1e-12,
        "require_local_min": False,
        "rng_seed": 123456,
    }


def test_parse_hessian_settings_with_seed():

    settings = {"rng_seed": 123, "iter_init": 2}
    res = BASE_CONFIG.parse_hessian_settings(settings)

    assert res["iter_init"] == 2
    # rng_seed built from seed
    assert res["rng_seed"] == 123


@patch("colibri.config.log.warning")
def test_parse_hessian_settings_unknown_key_warns(mock_warning):
    settings = {"tolerance": 1.0, "unknown": True}
    res = BASE_CONFIG.parse_hessian_settings(settings)
    # defaults returned and warning emitted
    assert res["tolerance"] == 1.0
    assert mock_warning.called
    args, _ = mock_warning.call_args
    assert isinstance(args[0], ConfigError)


@pytest.mark.parametrize(
    "settings, match",
    [
        ({"tolerance": 0}, "tolerance.*must be > 0"),
        ({"iter_init": 0}, "iter_init.*must be >= 1"),
        ({"grad_tol": 0.0}, "grad_tol.*must be > 0"),
        ({"min_hessian_eigval": 0.0}, "min_hessian_eigval.*must be > 0"),
    ],
)
def test_parse_hessian_settings_invalid_values(settings, match):
    with pytest.raises(ConfigError, match=match):
        BASE_CONFIG.parse_hessian_settings(settings)


# -----------------------------
#   parse blackjax settings
# -----------------------------


@patch("colibri.config.log.warning")
def test_parse_blackjax_settings_full(mock_warning, tmp_path):
    settings = {
        "n_posterior_samples": 200,
        "n_live": 100,
        "repeats": 5,
        "delete_fraction": 0.3,
        "log_precision": -5,
        "blackjax_seed": 42,
        "posterior_resampling_seed": 999,
        "log_dir": str(tmp_path / "custom_logs"),
        "unknown_key": "oops",  # triggers warning
        "sampler_plot": False,
        "algorithm": "nested_sampling",
    }

    result = BASE_CONFIG.parse_blackjax_settings(settings, tmp_path)

    expected = {
        "n_posterior_samples": 200,
        "n_live": 100,
        "repeats": 5,
        "delete_fraction": 0.3,
        "log_precision": -5,
        "blackjax_seed": 42,
        "posterior_resampling_seed": 999,
        "log_dir": str(tmp_path / "custom_logs"),
        "sampler_plot": False,
        "algorithm": "nested_sampling",
    }

    assert result == expected
    assert mock_warning.called


@patch("colibri.config.os.path.exists")
@patch("colibri.config.log.warning")
def test_parse_blackjax_settings_with_unknown_keys(mock_warning, mock_exists, tmp_path):
    # Test with unknown keys in settings
    settings = {
        "unknown_key": "value",
        "n_posterior_samples": 500,
        "posterior_resampling_seed": 78910,
        "sampler_plot": False,
    }

    # Mock the existence of the log directory
    mock_exists.return_value = False

    # Call the function
    blackjax_settings = BASE_CONFIG.parse_blackjax_settings(settings, tmp_path)

    # Check that the settings were parsed correctly
    expected_settings = {
        "n_posterior_samples": 500,
        "n_live": 500,
        "repeats": 3,
        "delete_fraction": 0.5,
        "log_precision": -3,
        "blackjax_seed": 0,
        "posterior_resampling_seed": 78910,
        "log_dir": str(tmp_path / "blackjax_logs"),
        "sampler_plot": False,
        "algorithm": "nested_sampling",
    }

    assert blackjax_settings == expected_settings
    assert mock_warning.called


def test_parse_blackjax_settings_nuts(tmp_path):
    result = BASE_CONFIG.parse_blackjax_settings(
        {
            "algorithm": "nuts",
            "blackjax_seed": 42,
            "num_chains": 2,
            "num_warmup": 100,
            "num_samples": 200,
            "sampler_plot": False,
        },
        tmp_path,
    )

    assert result == {
        "algorithm": "nuts",
        "blackjax_seed": 42,
        "n_posterior_samples": 1000,
        "posterior_resampling_seed": 123456,
        "sampler_plot": False,
        "log_dir": str(tmp_path / "blackjax_logs"),
        "num_chains": 2,
        "num_warmup": 100,
        "num_samples": 200,
        "target_acceptance_rate": 0.8,
        "max_num_doublings": 10,
    }


def test_blackjax_settings_exclude_other_algorithm_keys(
    tmp_path,
    caplog,
):
    result = BASE_CONFIG.parse_blackjax_settings(
        {
            "algorithm": "nuts",
            "n_live": 100,
        },
        tmp_path,
    )

    assert "n_live" not in result
    assert "n_live" in caplog.text


@pytest.mark.parametrize(
    "settings",
    [
        {"algorithm": "unknown"},
        {"algorithm": ["nuts"]},
        {"blackjax_seed": -1},
        {"n_posterior_samples": 0},
        {"sampler_plot": "true"},
        {"log_dir": ""},
        {"n_live": 1},
        {"delete_fraction": 0},
        {"algorithm": "nuts", "num_chains": 1},
        {"algorithm": "nuts", "num_samples": 3},
    ],
)
def test_invalid_blackjax_settings(settings, tmp_path):
    with pytest.raises(ConfigError):
        BASE_CONFIG.parse_blackjax_settings(
            settings,
            tmp_path,
        )


# -----------------------------
#   forward map selection
# -----------------------------


def test_produce_forward_map():
    """produce_forward_map returns an explicit node for every known type."""
    for forward_map_type in ("fktable", "smeft"):
        node = BASE_CONFIG.produce_forward_map(
            dataset_inputs=[], forward_map_type=forward_map_type
        )
        assert type(node) == reportengine.configparser.ExplicitNode

    with pytest.raises(ConfigError):
        BASE_CONFIG.produce_forward_map(dataset_inputs=[], forward_map_type="unknown")


def test_produce_forward_map_selects_provider():
    from colibri import forward_map

    assert (
        BASE_CONFIG.produce_forward_map(dataset_inputs=[]).value
        is forward_map.fktable_forward_map
    )
    assert (
        BASE_CONFIG.produce_forward_map(
            dataset_inputs=[], forward_map_type="smeft"
        ).value
        is forward_map.smeft_forward_map
    )


# -----------------------------
#   parse_smeft_settings
# -----------------------------

SMEFT_SETTINGS = {
    "parameters": [
        {"name": "OtG"},
        {"name": "Y", "linear_combination": {"Olq1": 1.5, "Oed": -6}},
    ],
}


def test_parse_smeft_settings():
    res = BASE_CONFIG.parse_smeft_settings(SMEFT_SETTINGS)

    assert res == {
        "backend": "simunet",
        "parameters": [
            {"name": "OtG", "linear_combination": {"OtG": 1.0}},
            {"name": "Y", "linear_combination": {"Olq1": 1.5, "Oed": -6.0}},
        ],
    }


@patch("colibri.config.log.warning")
def test_parse_smeft_settings_unknown_key_warns(mock_warning):
    BASE_CONFIG.parse_smeft_settings({**SMEFT_SETTINGS, "unknown": 1})
    args, _ = mock_warning.call_args
    assert isinstance(args[0], ConfigError)


@patch("colibri.config.log.warning")
def test_parse_smeft_settings_unknown_parameter_key_warns(mock_warning):
    res = BASE_CONFIG.parse_smeft_settings(
        {"parameters": [{"name": "OtG", "unknown": 1}]}
    )
    assert res["parameters"] == [{"name": "OtG", "linear_combination": {"OtG": 1.0}}]
    args, _ = mock_warning.call_args
    assert isinstance(args[0], ConfigError)
    assert "OtG" in str(args[0])


@pytest.mark.parametrize(
    "update, match",
    [
        ({"backend": "nope"}, "Unknown SMEFT backend"),
        ({"parameters": []}, "non-empty 'parameters'"),
        ({"parameters": [{"linear_combination": {"OtG": 1.0}}]}, "with a 'name'"),
        (
            {"parameters": [{"name": "Y", "linear_combination": [1, 2]}]},
            "must be a mapping",
        ),
        ({"parameters": [{"name": "OtG"}, {"name": "OtG"}]}, "Duplicate"),
    ],
)
def test_parse_smeft_settings_invalid(update, match):
    settings = {**SMEFT_SETTINGS, **update}
    with pytest.raises(ConfigError, match=match):
        BASE_CONFIG.parse_smeft_settings(settings)


# -----------------------------
#   fixed PDF
# -----------------------------


def test_parse_fixed_pdf_is_an_lhapdf_set():
    with patch.object(BASE_CONFIG, "parse_pdf", return_value="pdf") as mock_parse:
        assert BASE_CONFIG.parse_fixed_pdf("NNPDF40_nnlo_as_01180") == "pdf"
    mock_parse.assert_called_once_with("NNPDF40_nnlo_as_01180")


def test_produce_pdf_model_selects_provider():
    from colibri import pdf_model

    assert BASE_CONFIG.produce_pdf_model().value is pdf_model.no_pdf_model
    assert BASE_CONFIG.produce_pdf_model(fixed_pdf="a pdf").value is (
        pdf_model.fixed_pdf_model
    )


# -----------------------------
#   smeft_order in dataset_inputs
# -----------------------------


@patch("validphys.config.log.warning")
def test_parse_dataset_input_smeft_order(mock_warning):
    from validphys.core import DataSetInput

    res = BASE_CONFIG.parse_dataset_input(
        {
            "dataset": "ATLAS_TTBAR_13TEV_TOT_X-SEC",
            "variant": "legacy",
            "smeft_order": "EFT_NLO",
        }
    )

    assert type(res) is DataSetInput
    assert res.name == "ATLAS_TTBAR_13TEV_TOT_X-SEC"
    assert res.variant == ("legacy",)
    assert res.smeft_order == "EFT_NLO"
    # smeft_order is not reported as an unknown dataset key
    mock_warning.assert_not_called()


def test_parse_dataset_input_without_smeft_order():
    res = BASE_CONFIG.parse_dataset_input(
        {"dataset": "ATLAS_TTBAR_13TEV_TOT_X-SEC", "variant": "legacy"}
    )
    assert not hasattr(res, "smeft_order")


def test_parse_dataset_input_invalid_smeft_order():
    with pytest.raises(ConfigError, match="smeft_order"):
        BASE_CONFIG.parse_dataset_input(
            {"dataset": "ATLAS_TTBAR_13TEV_TOT_X-SEC", "smeft_order": 1}
        )


@patch("colibri.config.log.warning")
def test_produce_forward_map_warns_on_unused_smeft_order(mock_warning):
    from validphys.core import DataSetInput

    dsinput = DataSetInput(
        name="DS", cfac=(), frac=1, weight=1, custom_group="unset", variant=None
    )
    dsinput.smeft_order = "EFT_LO"
    inputs = [dsinput]

    BASE_CONFIG.produce_forward_map(dataset_inputs=inputs, forward_map_type="smeft")
    mock_warning.assert_not_called()

    BASE_CONFIG.produce_forward_map(dataset_inputs=inputs, forward_map_type="fktable")
    mock_warning.assert_called_once()


# -----------------------------
#   extra_prior_settings / extra_param_initialiser_settings
# -----------------------------


def test_parse_extra_prior_settings():
    from colibri.core import PriorSettings

    specs = {"bounds": {"norm": [0.5, 1.5]}}
    res = BASE_CONFIG.parse_extra_prior_settings({"prior_distribution_specs": specs})
    assert res == PriorSettings("uniform_parameter_prior", specs)


@pytest.mark.parametrize(
    "settings, match",
    [
        ({}, "'bounds' or 'min_val' and 'max_val'"),
        ({"prior_distribution_specs": {"min_val": -1}}, "'bounds' or 'min_val'"),
        (
            {
                "prior_distribution": "prior_from_gauss_posterior",
                "prior_distribution_specs": {"prior_fit": "fit"},
            },
            "not supported",
        ),
    ],
)
def test_parse_extra_prior_settings_errors(settings, match):
    with pytest.raises(ConfigError, match=match):
        BASE_CONFIG.parse_extra_prior_settings(settings)


@patch("colibri.config.log.warning")
def test_parse_extra_prior_settings_unknown_key_warns(mock_warning):
    BASE_CONFIG.parse_extra_prior_settings(
        {"prior_distribution_specs": {"min_val": 0, "max_val": 1}, "unknown": 1}
    )
    args, _ = mock_warning.call_args
    assert isinstance(args[0], ConfigError)


def test_parse_extra_param_initialiser_settings():
    assert BASE_CONFIG.parse_extra_param_initialiser_settings({}) == {"type": "zeros"}
    settings = {"type": "uniform", "min_val": 0.9, "max_val": 1.1}
    assert BASE_CONFIG.parse_extra_param_initialiser_settings(settings) == settings
    with pytest.raises(ConfigError, match="must be a mapping"):
        BASE_CONFIG.parse_extra_param_initialiser_settings("zeros")
