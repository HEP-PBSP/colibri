"""
colibri.config.py

Config module of colibri

Note: several functions are taken from validphys.config
"""

import hashlib
import logging
import os
import shutil
from collections.abc import Mapping

import jax
import jax.numpy as jnp
from colibri import closure_test, commondata_utils
from colibri import covmats as colibri_covmats
from colibri import forward_map as colibri_forward_map
from colibri import pdf_model as colibri_pdf_model
from colibri.constants import FLAVOUR_TO_ID_MAPPING
from colibri.core import IntegrabilitySettings, PriorSettings
from colibri.smeft import (
    SMEFT_BACKENDS,
    smeft_orders,
)
from nnpdf_data.coredata import generate_path_filtered_data
from reportengine.configparser import ConfigError, element_of, explicit_node
from validphys import covmats
from validphys.config import Config, Environment
from validphys.fkparser import load_fktable

log = logging.getLogger(__name__)


class EnvironmentError_(Exception):
    pass


class Environment(Environment):
    def __init__(
        self, replica_index=None, trval_index=0, float32=False, *args, **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.replica_index = replica_index
        self.trval_index = trval_index
        self.float32 = float32

        if self.float32:
            log.info("Using float32 precision")
            log.warning(
                "If running with ultranest, only SliceSampler is supported with float32 precision."
            )
            jax.config.update("jax_enable_x64", False)
        else:
            log.info("Using float64 precision")
            jax.config.update("jax_enable_x64", True)

    @classmethod
    def ns_dump_description(cls):
        return {
            "replica_index": "The MC replica index",
            "trval_index": "The Training/Validation split index",
            **super().ns_dump_description(),
        }

    def init_output(self):
        # Create the output folder
        if self.output_path and self.output_path.is_dir():
            log.warning(
                "Output folder exists: %s Overwriting contents" % self.output_path
            )
        else:
            try:
                self.output_path.mkdir()
            except OSError as e:
                raise EnvironmentError_(e) from e

        self.input_folder = self.output_path / "input"

        # Create the input folder and the root filter.yml file
        self.input_folder.mkdir(exist_ok=True)
        if self.config_yml:
            try:
                shutil.copy2(self.config_yml, self.input_folder / "runcard.yaml")
                shutil.copy2(self.config_yml, self.output_path / "filter.yml")
            except shutil.SameFileError:
                pass

            # Record a compatibility checksum, not a security guarantee.
            output_filename = self.output_path / "md5"
            with open(self.output_path / "filter.yml", "rb") as f:
                hash_md5 = hashlib.md5(f.read(), usedforsecurity=False).hexdigest()
            with open(output_filename, "w") as g:
                g.write(hash_md5)

            log.info(f"md5 {hash_md5} stored in {output_filename}")

        # Create the figures and tables folders
        self.figure_folder = self.output_path / "figures"
        self.figure_folder.mkdir(exist_ok=True)

        self.table_folder = self.output_path / "tables"
        self.table_folder.mkdir(exist_ok=True)


class colibriConfig(Config):
    """
    Config class inherits from validphys
    Config class
    """

    def produce_Q0(self, data):
        """
        Produces the scale Q0 at which the PDFs are evaluated in the fit
        by taking the Q0 from the theory that is used in the fit.

        Returns
        -------
        Q0: float
            Scale at which the PDFs are evaluated in the fit.
        """
        # NOTE: all fkspecs have the same theory and thus the same Q0.
        Q0 = load_fktable(data.datasets[0].fkspecs[0]).Q0
        log.info(f"Using Q0 = {Q0} GeV as the parametrisation scale.")
        return float(Q0)

    def produce_FIT_XGRID(self, data=None, posdatasets=None):
        """
        Produces the xgrid for the fit from the union of all xgrids

        Parameters
        ----------
        data: validphys.core.DataGroupSpec
            The data object containing all datasets

        posdatasets: validphys.core.PositivitySetSpec

        Returns
        -------
        FIT_XGRID: np.array
            array from the set defined as the union of all xgrids
        """

        # compute union of all xgrids
        xgrid_points = set()
        if data is not None:
            for ds in data.datasets:

                for fkspec in ds.fkspecs:
                    fk = load_fktable(fkspec)

                    # add fktable xgrid to a set
                    xgrid_points.update(fk.xgrid)

        # repeat the same for the positivity datasets if they are defined
        if posdatasets is not None:
            for posds in posdatasets:
                for fkspec in posds.fkspecs:
                    fk = load_fktable(fkspec)

                    # add fktable xgrid to a set
                    xgrid_points.update(fk.xgrid)

        xgrid = jnp.array(sorted(xgrid_points))
        log.info(
            f"Fitting x-grid consists of {len(xgrid)} points, ranging from {xgrid[0]} to {xgrid[-1]}."
        )
        return xgrid

    def parse_ultranest_settings(
        self,
        settings,
        output_path,
    ):
        """For a Nested Sampling fit, parses the ultranest_settings namespace from the runcard,
        and ensures the choice of settings is valid.
        """

        # Begin by checking that the user-supplied keys are known; warn the user otherwise.
        known_keys = {
            "n_posterior_samples",
            "posterior_resampling_seed",
            "ReactiveNS_settings",
            "Run_settings",
            "SliceSampler_settings",
            "ultranest_seed",
            "sampler_plot",
            "popstepsampler",
        }

        kdiff = settings.keys() - known_keys
        for k in kdiff:
            log.warning(
                ConfigError(
                    f"Key '{k}' in ultranest_settings not known.", k, known_keys
                )
            )

        # Now construct the ultranest_settings dictionary, checking the parameter combinations are
        # valid
        ultranest_settings = {}

        # Set the ultranest seed
        ultranest_settings["ultranest_seed"] = settings.get("ultranest_seed", 123456)

        # Set the posterior resampling parameters
        ultranest_settings["n_posterior_samples"] = settings.get(
            "n_posterior_samples", 1000
        )
        ultranest_settings["posterior_resampling_seed"] = settings.get(
            "posterior_resampling_seed", 123456
        )

        # Parse internal settings, if they are not mentioned, set to empty dict
        ultranest_settings["ReactiveNS_settings"] = settings.get(
            "ReactiveNS_settings", {}
        )
        ultranest_settings["Run_settings"] = settings.get("Run_settings", {})
        ultranest_settings["SliceSampler_settings"] = settings.get(
            "SliceSampler_settings", {}
        )

        # set sampler plot to True by default
        ultranest_settings["sampler_plot"] = settings.get("sampler_plot", True)

        # set popstepsampler to False by default
        ultranest_settings["popstepsampler"] = settings.get("popstepsampler", False)

        # Check that the ReactiveNS_settings key was provided, if not set to default
        if ultranest_settings["ReactiveNS_settings"]:
            # Set the directory where the ultranest logs will be stored; by default
            # they are stored in output_path/ultranest_logs
            ultranest_settings["ReactiveNS_settings"]["log_dir"] = settings[
                "ReactiveNS_settings"
            ].get("log_dir", str(output_path / "ultranest_logs"))

            ultranest_settings["ReactiveNS_settings"]["resume"] = settings[
                "ReactiveNS_settings"
            ].get("resume", False)

            ultranest_settings["ReactiveNS_settings"]["vectorized"] = settings[
                "ReactiveNS_settings"
            ].get("vectorized", False)
        else:
            ultranest_settings["ReactiveNS_settings"]["log_dir"] = str(
                output_path / "ultranest_logs"
            )
            ultranest_settings["ReactiveNS_settings"]["resume"] = False
            ultranest_settings["ReactiveNS_settings"]["vectorized"] = False

        # In the case that the fit is resuming from a previous ultranest fit, the logs
        # directory must exist
        if ultranest_settings["ReactiveNS_settings"]["resume"]:
            if not os.path.exists(ultranest_settings["ReactiveNS_settings"]["log_dir"]):
                raise FileNotFoundError(
                    "Could not find previous ultranest fit at "
                    + str(ultranest_settings["ReactiveNS_settings"]["log_dir"])
                    + "."
                )

            log.info(
                "Resuming ultranest fit from "
                + str(ultranest_settings["ReactiveNS_settings"]["log_dir"])
                + "."
            )

        # If the resume option is false, ultranest expects "overwrite" instead
        if not ultranest_settings["ReactiveNS_settings"]["resume"]:
            ultranest_settings["ReactiveNS_settings"]["resume"] = "overwrite"

        return ultranest_settings

    def parse_blackjax_settings(self, settings, output_path):
        """Parse common and algorithm-specific BlackJAX settings."""
        from colibri.blackjax_samplers import get_sampler
        from colibri.blackjax_samplers._common import (
            COMMON_SETTINGS,
            validate_common_settings,
        )

        if not isinstance(settings, dict):
            raise ConfigError(
                "blackjax_settings must be a mapping.",
                "blackjax_settings",
            )

        algorithm = settings.get("algorithm", "nested_sampling")

        try:
            sampler = get_sampler(algorithm)
        except ValueError as error:
            raise ConfigError(
                str(error),
                "algorithm",
            ) from error

        defaults = {
            **COMMON_SETTINGS,
            **sampler.SETTINGS,
            "algorithm": algorithm,
            "log_dir": str(output_path / "blackjax_logs"),
        }

        known_keys = set(defaults)

        for key in settings.keys() - known_keys:
            log.warning(
                ConfigError(
                    f"Key '{key}' in blackjax_settings " f"not known for {algorithm}.",
                    key,
                    known_keys,
                )
            )

        parsed = {
            name: settings.get(name, default) for name, default in defaults.items()
        }

        try:
            validate_common_settings(parsed)
            sampler.validate(parsed)
        except ValueError as error:
            raise ConfigError(
                str(error),
                "blackjax_settings",
            ) from error

        parsed["log_dir"] = os.fspath(parsed["log_dir"])

        return parsed

    def parse_positivity_penalty_settings(self, settings):
        """
        Parses the positivity_penalty_settings namespace from the runcard,
        and ensures the choice of settings is valid.
        """
        # Begin by checking that the user-supplied keys are known; warn the user otherwise.
        known_keys = {
            "alpha",
            "lambda_positivity",
            "positivity_penalty",
        }

        kdiff = settings.keys() - known_keys
        for k in kdiff:
            log.warning(
                ConfigError(
                    f"Key '{k}' in positivity_penalty_settings not known.",
                    k,
                    known_keys,
                )
            )

        # Now construct the positivity_penalty_settings dictionary, checking the parameter
        # combinations are valid
        positivity_penalty_settings = {}

        # Set the positivity penalty parameters
        positivity_penalty_settings["positivity_penalty"] = settings.get(
            "positivity_penalty", False
        )
        positivity_penalty_settings["alpha"] = settings.get("alpha", 1e-7)
        positivity_penalty_settings["lambda_positivity"] = settings.get(
            "lambda_positivity", 3000
        )

        return positivity_penalty_settings

    def parse_integrability_settings(self, settings):
        """
        Parses the integrability settings defined in the runcard
        into an IntegrabilitySettings dataclass.
        """

        known_keys = {
            "integrability",
            "integrability_specs",
        }

        kdiff = settings.keys() - known_keys
        for k in kdiff:
            # raise error if key not in known keys as otherwise IntegrabilitySettigs would
            # be passed an uknown key
            raise (
                ConfigError(
                    f"Key '{k}' in integrability_settings not known.",
                    k,
                    known_keys,
                )
            )

        integrability_settings = {}

        integrability_settings["integrability"] = settings.get("integrability", False)
        integrability_settings["integrability_specs"] = settings.get(
            "integrability_specs", {}
        )

        # assign default values
        integrability_settings["integrability_specs"].setdefault(
            "lambda_integrability", 100
        )
        integrability_settings["integrability_specs"].setdefault(
            "evolution_flavours", [9, 10]
        )  # T3 and T8 as default
        integrability_settings["integrability_specs"].setdefault(
            "integrability_xgrid", [2.00000000e-07]
        )  # last point of XGRID as default

        if integrability_settings["integrability_specs"]["evolution_flavours"] != [
            9,
            10,
        ]:  # only process if not default

            ev_fls = []

            for ev_fl in integrability_settings["integrability_specs"][
                "evolution_flavours"
            ]:
                if ev_fl not in FLAVOUR_TO_ID_MAPPING.keys():
                    raise (
                        ConfigError(
                            f"evolution_flavours ids can only be taken from  {FLAVOUR_TO_ID_MAPPING.keys()}"
                        )
                    )
                ev_fls.append(FLAVOUR_TO_ID_MAPPING[ev_fl])

            # convert strings to numeric indexes
            integrability_settings["integrability_specs"]["evolution_flavours"] = ev_fls

        return IntegrabilitySettings(**integrability_settings)

    # The three production rules below are fallbacks: reportengine only uses a
    # production rule when the key is absent from the runcard, so they make the
    # positivity and integrability constraints optional.

    def produce_positivity_penalty_settings(self):
        """
        Default positivity_penalty_settings (penalty switched off), used when
        the runcard does not define them.
        """
        return self.parse_positivity_penalty_settings({})

    def produce_integrability_settings(self):
        """
        Default integrability_settings (penalty switched off), used when the
        runcard does not define them.
        """
        return self.parse_integrability_settings({})

    def produce_posdatasets(self, positivity=None):
        """
        Same as validphys, but a runcard without a `positivity` key is allowed
        and gives no positivity datasets.
        """
        if positivity is None:
            return []
        return super().produce_posdatasets(positivity)

    def parse_prior_settings(self, settings):
        """
        Parses the prior_settings namespace from the runcard,
        into the core.PriorSettings dataclass.
        """
        # Begin by checking that the user-supplied keys are known; warn the user otherwise.
        known_keys = {
            "prior_distribution",
            "prior_distribution_specs",
        }

        kdiff = settings.keys() - known_keys
        for k in kdiff:
            log.warning(
                ConfigError(f"Key '{k}' in prior_settings not known.", k, known_keys)
            )

        # Now construct the prior_settings dictionary, checking the parameter combinations are valid
        prior_settings = {}

        # Set the prior distribution
        prior_settings["prior_distribution"] = settings.get(
            "prior_distribution", "uniform_parameter_prior"
        )

        # Set the prior distribution specs
        # log warning if the user has not provided the prior_distribution_specs and the prior distribution is uniform
        if (settings["prior_distribution"] == "uniform_parameter_prior") and (
            "prior_distribution_specs" not in settings
        ):
            log.warning(
                ConfigError(
                    "prior_distribution_specs not found in prior_settings. Using default [-1,1] values for uniform_parameter_prior.",
                )
            )

        # raise error if prior_distribution_specs is not provided for prior_from_gauss_posterior
        if (settings["prior_distribution"] == "prior_from_gauss_posterior") and (
            "prior_distribution_specs" not in settings
        ):
            raise ConfigError(
                "prior_distribution_specs not found in prior_settings. Please provide prior_distribution_specs for prior_from_gauss_posterior."
            )

        prior_settings["prior_distribution_specs"] = settings.get(
            "prior_distribution_specs", {"max_val": 1.0, "min_val": -1.0}
        )

        return PriorSettings(**prior_settings)

    def parse_extra_prior_settings(self, settings):
        """
        Parses the extra_prior_settings namespace: the prior of the extra
        parameters of the forward map (e.g. SMEFT Wilson coefficients), which
        ``prior_settings`` does not cover. Same structure as ``prior_settings``;
        only ``uniform_parameter_prior`` is supported.

        Example
        -------
        ::

            extra_prior_settings:
              prior_distribution: uniform_parameter_prior
              prior_distribution_specs:
                bounds: {norm: [0.5, 1.5]}      # or min_val / max_val

        Returns
        -------
        PriorSettings
        """
        known_keys = {"prior_distribution", "prior_distribution_specs"}
        for k in settings.keys() - known_keys:
            log.warning(
                ConfigError(
                    f"Key '{k}' in extra_prior_settings not known.", k, known_keys
                )
            )

        prior_distribution = settings.get(
            "prior_distribution", "uniform_parameter_prior"
        )
        if prior_distribution != "uniform_parameter_prior":
            raise ConfigError(
                f"extra_prior_settings: prior_distribution '{prior_distribution}' is "
                "not supported, only uniform_parameter_prior.",
                prior_distribution,
                ["uniform_parameter_prior"],
            )

        specs = settings.get("prior_distribution_specs")
        if not isinstance(specs, dict) or not (
            "bounds" in specs or {"min_val", "max_val"} <= specs.keys()
        ):
            raise ConfigError(
                "extra_prior_settings must have prior_distribution_specs with "
                "either 'bounds' or 'min_val' and 'max_val'."
            )

        return PriorSettings(
            prior_distribution=prior_distribution, prior_distribution_specs=specs
        )

    def parse_extra_param_initialiser_settings(self, settings):
        """
        Parses the extra_param_initialiser_settings namespace: the initialiser of
        the extra parameters of the forward map, with the same options as
        ``param_initialiser_settings``. The default type is ``zeros``.

        Example
        -------
        ::

            extra_param_initialiser_settings:
              type: uniform
              min_val: 0.9
              max_val: 1.1
        """
        if not isinstance(settings, dict):
            raise ConfigError("extra_param_initialiser_settings must be a mapping.")
        return {"type": "zeros", **settings}

    def parse_analytic_settings(
        self,
        settings,
    ):
        """For an analytic fit, parses the analytic_settings namespace from the runcard,
        and ensures the choice of settings is valid.
        """

        # Begin by checking that the user-supplied keys are known; warn the user otherwise.
        known_keys = {
            "n_posterior_samples",
            "sampling_seed",
            "full_sample_size",
            "sampler_plot",
        }

        kdiff = settings.keys() - known_keys
        for k in kdiff:
            log.warning(
                ConfigError(f"Key '{k}' in analytic_settings not known.", k, known_keys)
            )

        # Now construct the analytic_settings dictionary, checking the parameter combinations are
        # valid
        analytic_settings = {}

        # Set the sampling seed
        analytic_settings["sampling_seed"] = settings.get("sampling_seed", 123456)

        # Set the posterior resampling parameters
        analytic_settings["n_posterior_samples"] = settings.get(
            "n_posterior_samples", 100
        )

        # Set the full sample size
        analytic_settings["full_sample_size"] = settings.get("full_sample_size", 1000)

        # Set whether to generate a corner plot
        analytic_settings["sampler_plot"] = settings.get("sampler_plot", True)

        return analytic_settings

    def parse_hessian_settings(self, settings):
        """
        Parses the hessian_settings namespace from the runcard and ensures
        the choice of settings is valid.

        Expected keys
        -------------
        - tolerance: float > 0
        - iter_init: int >= 1. Number of different parameter initialisations to try in the gradient descent
        - n_eigvec: int >= 1
        - rng_seed: int (optional)
        - grad_tol: float > 0 (optional, gradient norm tolerance for local-min check)
        - min_hessian_eigval: float > 0 (optional, PD check epsilon)
        - require_local_min: bool (optional, fail if local-min checks fail)
        """

        # Warn on unknown keys to help users catch typos
        known_keys = {
            "tolerance",
            "iter_init",
            "n_eigvec",
            "rng_seed",
            "grad_tol",
            "min_hessian_eigval",
            "require_local_min",
        }

        kdiff = settings.keys() - known_keys
        for k in kdiff:
            log.warning(
                ConfigError(f"Key '{k}' in hessian_settings not known.", k, known_keys)
            )

        # Defaults
        hessian_settings = {}
        hessian_settings["tolerance"] = float(settings.get("tolerance", 1.0))
        hessian_settings["iter_init"] = int(settings.get("iter_init", 1))
        hessian_settings["grad_tol"] = float(settings.get("grad_tol", 1e-6))
        hessian_settings["min_hessian_eigval"] = float(
            settings.get("min_hessian_eigval", 1e-12)
        )
        hessian_settings["require_local_min"] = bool(
            settings.get("require_local_min", False)
        )
        hessian_settings["rng_seed"] = int(settings.get("rng_seed", 123456))
        hessian_settings["n_eigvec"] = int(settings.get("n_eigvec", 20))

        # Validate values
        if hessian_settings["tolerance"] <= 0:
            raise ConfigError("'tolerance' in hessian_settings must be > 0")
        if hessian_settings["iter_init"] < 1:
            raise ConfigError("'iter_init' in hessian_settings must be >= 1")
        if hessian_settings["grad_tol"] <= 0:
            raise ConfigError("'grad_tol' in hessian_settings must be > 0")
        if hessian_settings["min_hessian_eigval"] <= 0:
            raise ConfigError("'min_hessian_eigval' in hessian_settings must be > 0")

        return hessian_settings

    def parse_optimizer_settings(self, settings):
        """
        For a gradient descent based fit. Parses the optimizer_settings namespace from the runcard.
        """
        # Begin by checking that the user-supplied keys are known; warn the user otherwise.
        known_keys = {"clipnorm", "optimizer", "optimizer_hyperparams", "scheduler"}

        kdiff = settings.keys() - known_keys
        for k in kdiff:
            log.warning(
                ConfigError(
                    f"Key '{k}' in optimizer_settings not known.", k, known_keys
                )
            )

        optimizer_settings = {}

        optimizer_settings["optimizer_hyperparams"] = settings.get(
            "optimizer_hyperparams", {}
        )
        optimizer_settings["optimizer"] = settings.get("optimizer", "adam")
        optimizer_settings["clipnorm"] = settings.get("clipnorm", None)
        optimizer_settings["scheduler"] = settings.get("scheduler", None)

        return optimizer_settings

    def parse_smeft_settings(self, settings):
        """
        Parses the smeft_settings namespace from the runcard into a dict with
        keys ``backend`` and ``parameters``. Each parameter
        is ``{"name": str, "linear_combination": {operator: coefficient}}``,
        with ``linear_combination`` defaulting to ``{name: 1.0}``. Only used
        with ``forward_map_type: smeft``.
        The datasets receiving a SMEFT correction are selected with the
        ``smeft_order`` key in ``dataset_inputs`` (see parse_dataset_input).

        Example
        -------
        ::

            smeft_settings:
              backend: simunet          # source of the K-factors (default: simunet)
              parameters:
                - {name: OtG}
                - name: Y
                  linear_combination: {Olq1: 1.51606, Oed: -6.0606}
        """
        section = "smeft_settings"
        known_keys = {"backend", "parameters"}
        kdiff = settings.keys() - known_keys
        for k in kdiff:
            log.warning(
                ConfigError(f"Key '{k}' in {section} not known.", k, known_keys)
            )

        backend = settings.get("backend", "simunet")
        if backend not in SMEFT_BACKENDS:
            raise ConfigError(
                f"Unknown SMEFT backend '{backend}'.", backend, SMEFT_BACKENDS.keys()
            )

        return {
            "backend": backend,
            "parameters": self._parse_extra_parameters(settings, section),
        }

    @staticmethod
    def _parse_extra_parameters(settings, section):
        raw_parameters = settings.get("parameters")
        if not isinstance(raw_parameters, list) or not raw_parameters:
            raise ConfigError(f"{section} must define a non-empty 'parameters' list.")

        parameters = []
        for par in raw_parameters:
            if not isinstance(par, dict) or "name" not in par:
                raise ConfigError(
                    f"Each entry of {section} 'parameters' must be a mapping with a 'name', got {par}."
                )
            par_keys = {"name", "linear_combination"}
            for k in par.keys() - par_keys:
                log.warning(
                    ConfigError(
                        f"Key '{k}' in {section} parameter '{par['name']}' not known.",
                        k,
                        par_keys,
                    )
                )
            linear_combination = par.get("linear_combination", {})
            if not isinstance(linear_combination, dict):
                raise ConfigError(
                    f"'linear_combination' of parameter '{par['name']}' must be a mapping."
                )
            name = str(par["name"])
            parameter = {
                "name": name,
                "linear_combination": {
                    str(op): float(coeff)
                    for op, coeff in (linear_combination or {name: 1.0}).items()
                },
            }
            parameters.append(parameter)

        names = [p["name"] for p in parameters]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ConfigError(f"Duplicate parameter names: {sorted(duplicates)}")

        return parameters

    @element_of("dataset_inputs")
    def parse_dataset_input(self, dataset: Mapping, allow_legacy_names: bool = True):
        """
        As validphys' parse_dataset_input, plus the optional ``smeft_order`` key:
        the perturbative order of the SMEFT K-factors (e.g. ``EFT_LO`` or
        ``EFT_NLO`` for SIMUnet). Datasets with the key receive a SMEFT
        correction in SMEFT fits or contaminated closure tests.

        Example
        -------
        ::

            dataset_inputs:
            - {dataset: ATLAS_TTBAR_13TEV_TOT_X-SEC, variant: legacy, smeft_order: EFT_NLO}
            - {dataset: SLAC_NC_NOTFIXED_P_EM-F2, variant: legacy_dw}
        """
        if not isinstance(dataset, Mapping) or "smeft_order" not in dataset:
            return super().parse_dataset_input(dataset, allow_legacy_names)

        dataset = dict(dataset)
        smeft_order = dataset.pop("smeft_order")
        if not isinstance(smeft_order, str):
            raise ConfigError(
                f"'smeft_order' must be a string (e.g. EFT_NLO), got {smeft_order!r} "
                f"({dataset.get('dataset')})."
            )
        dataset_input = super().parse_dataset_input(dataset, allow_legacy_names)
        # validphys' DataSetInput has no field for it: attach it as an attribute
        dataset_input.smeft_order = smeft_order
        return dataset_input

    @explicit_node
    def produce_forward_map(
        self,
        dataset_inputs,
        forward_map_type: str = "fktable",
    ):
        """
        Produces the forward_map node in the reportengine dag, according to
        the ``forward_map_type`` runcard key:

        - ``fktable`` (default): colibri.forward_map.fktable_forward_map
        - ``smeft``: colibri.forward_map.smeft_forward_map, requires ``smeft_settings``
        """
        if forward_map_type != "smeft" and smeft_orders(dataset_inputs):
            log.warning(
                "Some dataset_inputs have a smeft_order, but forward_map_type is not "
                "smeft: no SMEFT correction is applied."
            )

        if forward_map_type == "fktable":
            return colibri_forward_map.fktable_forward_map
        elif forward_map_type == "smeft":
            return colibri_forward_map.smeft_forward_map
        raise ConfigError(
            f"Unknown forward_map_type: {forward_map_type}",
            forward_map_type,
            ["fktable", "smeft"],
        )

    def parse_closure_test_extra_params_settings(self, settings):
        """Read fixed values for the selected forward map's extra parameters."""
        if not isinstance(settings, dict) or set(settings) != {"parameters"}:
            raise ConfigError(
                "closure_test_extra_params_settings accepts only 'parameters'."
            )
        entries = settings["parameters"]
        if isinstance(entries, dict):
            parameters = entries
            entries = []
            for name, spec in parameters.items():
                if not isinstance(spec, dict):
                    spec = {"value": spec}
                if "name" in spec:
                    raise ConfigError(f"Closure parameter '{name}' already has a name.")
                entries.append({"name": name, **spec})
        if not isinstance(entries, list) or not entries:
            raise ConfigError(
                "Provide a non-empty mapping of closure parameter values."
            )

        values = {}
        definitions = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise ConfigError("Each closure parameter requires a name.")
            name = entry["name"]
            if type(entry.get("value")) not in (int, float):
                raise ConfigError(
                    f"Closure parameter '{name}' requires a numeric value."
                )
            values[name] = entry["value"]
            definitions.append({k: v for k, v in entry.items() if k != "value"})

        return {
            "parameters": values,
            "definitions": self._parse_extra_parameters(
                {"parameters": definitions}, "closure_test_extra_params_settings"
            ),
        }

    @explicit_node
    def produce_closure_test_predictions(self, closure_test_extra_params_settings=None):
        """Only request a forward map when injecting extra parameters."""
        if closure_test_extra_params_settings is None:
            return closure_test.closure_pdf_predictions
        return closure_test.extra_params_closure_predictions

    @explicit_node
    def produce_closure_test_forward_map(
        self, dataset_inputs, forward_map_type="fktable"
    ):
        """Build a separate map with the generating PDF and injected parameters."""
        provider = self.produce_forward_map(dataset_inputs, forward_map_type).value
        return colibri_forward_map.with_closure_pdf(provider)

    @explicit_node
    def produce_commondata_tuple(
        self,
        closure_test_level=False,
        use_fitcommondata=False,
        closure_test_extra_params_settings=None,
    ):
        """
        Produces a commondata tuple node in the reportengine dag
        according to some options

        Note: when use_fitcommondata is True, `data` already carries the
        commondata of the fit, so that experimental_commondata_tuple returns it.
        """
        if use_fitcommondata and closure_test_level is not False:
            raise ConfigError(
                "use_fitcommondata cannot be used together with closure_test_level: "
                "set closure_test_level to False to fit the data stored in the fit."
            )

        if closure_test_level is False:
            if closure_test_extra_params_settings is not None:
                raise ConfigError(
                    "closure_test_extra_params_settings requires closure_test_level 0 or 1."
                )
            return commondata_utils.experimental_commondata_tuple
        elif closure_test_level == 0:
            return commondata_utils.level_0_commondata_tuple
        elif closure_test_level == 1:
            return commondata_utils.level_1_commondata_tuple
        else:
            raise ConfigError(
                "closure_test_level must be either False, 0 or 1, if not specified in the runcard then Experimental data is used."
            )

    def produce_dataset(
        self,
        *,
        dataset_input,
        theoryid,
        cuts,
        use_fitcommondata=False,
        fit=None,
        check_plotting: bool = False,
    ):
        """
        Same as validphys.config.Config.produce_dataset, but raises a ConfigError
        when use_fitcommondata is True and the fit has no data for the dataset.
        """
        if use_fitcommondata and fit is not None:
            data_path, _ = generate_path_filtered_data(fit.path, dataset_input.name)
            if not data_path.exists():
                raise ConfigError(
                    f"No fit data found for {dataset_input.name} in fit {fit.name} ({data_path})"
                )
        return super().produce_dataset(
            dataset_input=dataset_input,
            theoryid=theoryid,
            cuts=cuts,
            use_fitcommondata=use_fitcommondata,
            fit=fit,
            check_plotting=check_plotting,
        )

    @explicit_node
    def produce_general_covariance_matrix(self, use_t0_covmat: bool = True):
        """
        Produces the covariance matrix used in the fit and noise generation for level 1 data and MC replicas.
        This covariance matrix is used in:
        - commondata_utils.central_covmat_index
        - mc_log_likelihood for the monte carlo fit
        """
        if use_t0_covmat:
            return colibri_covmats.dataset_inputs_t0_covmat_from_systematics
        else:
            return colibri_covmats.dataset_inputs_covmat_from_systematics

    def parse_closure_test_pdf(self, name):
        """PDF set used to generate fakedata"""
        if name == "colibri_model":
            return name
        else:
            return self.parse_pdf(name)

    def produce_flavour_indices(self, flavour_mapping=None):
        """
        Produce flavour indices according to flavour_mapping.

        Parameters
        ----------
        flavour_mapping: list, default is None
            list of flavours names in the evolution basis
            (see e.g. validphys.convolution.FK_FLAVOURS).
            Specified by the user in the runcard.
        """

        if flavour_mapping is not None:
            indices = []
            for fl in flavour_mapping:
                if fl in FLAVOUR_TO_ID_MAPPING.keys():
                    indices.append(FLAVOUR_TO_ID_MAPPING[fl])
                else:
                    raise KeyError(f"flavour {fl} not found in FLAVOUR_TO_ID_MAPPING")
            return indices

        return None

    def parse_fixed_pdf(self, name):
        """LHAPDF set used as a fixed PDF (see produce_pdf_model)."""
        return self.parse_pdf(name)

    @explicit_node
    def produce_pdf_model(self, fixed_pdf=None):
        """
        Produces the pdf_model node. Base colibri has no PDF model of its own:

        - if ``fixed_pdf`` is given, the PDF is fixed to that LHAPDF set (the
          central member, or replica N when run with ``-rep N``), see colibri.pdf_model.fixed_pdf_model. Combined with
          ``forward_map_type: smeft`` this gives a SMEFT-only fit.
        - otherwise None. PDF models override this method in their config.
        """
        if fixed_pdf is None:
            return colibri_pdf_model.no_pdf_model
        return colibri_pdf_model.fixed_pdf_model
