.. _smeft:

SMEFT forward map
=================

Colibri can fit SMEFT Wilson coefficients together with the PDF parameters of
*any* PDF model. The theory predictions computed from the FK tables are
rescaled by SMEFT K-factors:

.. math::

    T_{\rm SMEFT} = T_{\rm SM}\left(1 + \sum_i c_i L_i + \sum_{i,j} c_i c_j Q_{ij}\right),

where :math:`L_i` (and, optionally, :math:`Q_{ij}`) are the SMEFT responses
normalised to the SM prediction they were computed with. The Wilson
coefficients are the *extra* parameters of the forward map: they are appended
to the PDF parameters, and appear in the fit outputs under the names given in
the runcard.

The prior and initialisation of the Wilson coefficients are set separately
from those of the PDF parameters (see :ref:`extra_parameters_prior`), so any
PDF model app, including one that overrides ``bayesian_prior`` or
``pdf_initial_parameters``, can be used with the SMEFT forward map unchanged.

Setting up a SMEFT fit
----------------------

Template runcards:
``colibri/examples/les_houches_example/runcards/lh_smeft_fit_closure_test.yaml``
(Les Houches PDF and Wilson coefficients fitted together, run with
``les_houches_exe``) and ``colibri/examples/runcards/smeft_fixed_pdf_fit.yaml``
(SMEFT-only fit with a fixed PDF, run with ``colibri``).

The SMEFT forward map (see :ref:`forward_map`) is selected with
``forward_map_type: smeft``, and configured with ``smeft_settings`` and the
``smeft_order`` key of ``dataset_inputs``:

.. code-block:: yaml

    dataset_inputs:
    - {dataset: SLAC_NC_NOTFIXED_P_EM-F2, variant: legacy_dw}    # SM only
    - {dataset: ATLAS_TTBAR_13TEV_TOT_X-SEC, variant: legacy, smeft_order: EFT_NLO}
    - {dataset: ATLAS_Z0_7TEV_49FB_HIMASS, variant: legacy, smeft_order: EFT_LO}

    forward_map_type: smeft

    smeft_settings:
      backend: simunet        # source of the K-factors (default: simunet)
      parameters:
        - {name: OtG}
        - name: Y
          linear_combination: {Olq1: 1.51606, Oed: -6.0606, Oeu: 12.1394,
                               Olu: 6.0606, Old: -3.0394, Oqe: 3.0394}

- ``smeft_order`` (in ``dataset_inputs``): marks the datasets receiving a
  SMEFT correction, and the perturbative order of their K-factors, as named
  by the backend (``EFT_LO`` or ``EFT_NLO`` for SIMUnet). Datasets without it
  are SM only. It is ignored, with a warning, unless ``forward_map_type: smeft``.
- ``parameters``: the SMEFT fit parameters. A parameter is a single operator
  (by default, the one with the same name) or a ``linear_combination`` of
  operators. The fitted value is the coefficient of that operator or
  combination; a parameter is rescaled through its ``linear_combination``.

The prior of the Wilson coefficients is uniform, set with
``extra_prior_settings``; their initial values (Monte Carlo and Hessian fits)
are set with ``extra_param_initialiser_settings`` and default to zero.
``prior_settings`` and ``param_initialiser_settings`` cover the PDF parameters
only:

.. code-block:: yaml

    extra_prior_settings:
      prior_distribution_specs:
        bounds: {OtG: [-5, 5], Y: [-5, 5]}    # or min_val / max_val

    extra_param_initialiser_settings:         # optional, default: zeros
      type: uniform
      bounds: {OtG: [-1, 1], Y: [-1, 1]}

K-factor backends
-----------------

Where the K-factors come from is delegated to a backend, selected with
``smeft_settings: {backend: ...}`` among those in
:data:`colibri.smeft.SMEFT_BACKENDS`.
Cuts, data ordering and the forward map itself do not depend on the
backend.

- ``simunet``: reads the SIMU-factor files of
  `SIMUnet <https://github.com/scarlehoff/SIMUnet>`_. Install it with the
  ``smeft`` extra::

      pip install "colibri[smeft]"

A new backend is a class, constructed without arguments, that returns the
responses of one dataset, for all its points (before cuts), added to
``SMEFT_BACKENDS``:

.. code-block:: python

    class SMEFiTBackend:
        def dataset_responses(self, dataset, order, parameters):
            # parameters: [{"name": ..., "linear_combination": {operator: coeff}}]
            # linear: (n_params, n_points)
            # quadratic: (n_params, n_params, n_points), or None
            ...
            return linear, quadratic

    SMEFT_BACKENDS["smefit"] = SMEFiTBackend

.. note::

    When fitting the PDF too, the forward map is non-linear in the parameters
    (PDF times Wilson coefficients), so the analytic fit cannot be used. With a
    fixed PDF and linear K-factors it can, see below.

SMEFT-only fits with a fixed PDF
--------------------------------

To fit only the Wilson coefficients, fix the PDF to any LHAPDF set with the
``fixed_pdf`` key and run the plain ``colibri`` executable:

.. code-block:: yaml

    fixed_pdf: NNPDF40_nnlo_as_01180

    forward_map_type: smeft
    smeft_settings: {...}

    extra_prior_settings:
      prior_distribution_specs: {min_val: -5, max_val: 5}

    actions_:
    - run_analytic_fit           # or run_ultranest_fit, run_monte_carlo_fit, ...

- The PDF model then has no parameters: the fit parameters are only the
  Wilson coefficients, and the SM predictions are computed once at the start
  instead of at every likelihood evaluation. ``prior_settings`` and
  ``param_initialiser_settings`` are not needed.
- With linear K-factors (all SIMUnet ones) the predictions are linear in the
  coefficients, so ``run_analytic_fit`` gives the exact Gaussian posterior.
- The central member of the set is used. A Monte Carlo fit run with ``-rep N``
  uses replica ``N`` instead (the set must then be a Monte Carlo set), so that
  the PDF uncertainty is propagated to the coefficients across replicas.
- No PDF replicas or exportgrids are written, and there is nothing to run
  ``evolve_fit`` on. ``mc_postfit`` and the resampling scripts still work on
  the coefficients.
- Positivity and integrability penalties would be constant with a fixed PDF:
  if switched on in the runcard they are switched off, with a warning. The
  ``positivity`` datasets are not needed.
- ``fixed_pdf`` is read by the base colibri config; PDF model apps define their
  own ``produce_pdf_model`` and ignore it.
