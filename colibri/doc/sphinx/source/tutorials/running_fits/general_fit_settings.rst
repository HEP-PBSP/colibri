.. _general_settings:

================
General Settings
================

In this section, we discuss some settings that can be included in
Colibri runcards that are relevant to any type of fit.

.. _running_positivity:

Imposing Positivity Constraints on a Fit
----------------------------------------

This section describes how to impose positivity constraints on a
Colibri PDF fit.

You may have noticed these settings on some of the runcards shown
in the previous tutorials:

.. code-block::

    positivity:                            # Positivity datasets, used in the positivity penalty.
        posdatasets:
        - {dataset: NNPDF_POS_2P24GEV_F2U, variant: None, maxlambda: 1e6}

    positivity_penalty_settings:
        positivity_penalty: false
        alpha: 1e-7                           
        lambda_positivity: 0  

To impose positivity constraints on a PDF fit, you can simply set
``positivity_penalty`` to ``true``. You can also add more detasets
under ``posdatasets``.

These settings are optional: a runcard without ``positivity``,
``positivity_penalty_settings`` or ``integrability_settings`` runs with the
corresponding constraint switched off.

``positivity_penalty_settings``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``alpha``: Defaults to ``1e-07``.
* ``lambda_positivity``: Defaults to ``3000``.


.. _running_integrability:

Imposing Integrability Constraints on a Fit
-------------------------------------------

To impose integrability constraints on a Colibri PDF fit
you need to include the following settings:

.. code-block::

  integrability_settings:
    integrability: true
    integrability_specs:
        lambda_integrability: 50
        evolution_flavours: [T3, T8, g]

``integrability_settings``
^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``lambda_integrability``: The strength of the integrability penalty.
* ``evolution_flavours``: The flavours to which the integrability penalty will be applied.

To read about how integrability is related to the likelihood function refer to
:ref:`this section <integrability-theory>`.