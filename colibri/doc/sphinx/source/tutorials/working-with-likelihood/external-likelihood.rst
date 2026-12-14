.. _external-likelihood:

#######################################
Implementing an External log-Likelihood
#######################################

In some cases, you may want to add an extra term to the :ref:`log-likelihood function <likelihood>`,
for example to impose some form of regularisation.

In Colibri, this can be done by defining an external log-likelihood script, which must
define a **class** for the extra log-likelihood term, and a **method** that returns the
log-likelihood.

*********************************************
Example: Extra Term for the Les Houches Model
*********************************************

In this example, we look at implementing a regularising term to the log-likelihood for the
:ref:`les Houches <in_les_houches>`. Specifically, we add the following term to the
log-likelihood, which has no mathematical or phyical significance, but is only a simple
example of an extra penalty:

.. math::
    :label: eq-extra-loglikelihood-term

    -0.01|f|^2.



This extra term can be added to the native log-likelihood in Colibri by including
a python script as the following, which we call ``lh_external_loglikelihood.py``.

.. literalinclude:: ../../../../../examples/les_houches_example/les_houches_example/lh_external_loglikelihood.py
   :language: python


Note that this script includes:

* a **class** called ``lh_external_loglikelihood``, which defines the extra term,
* a **method**, ``compute_loglikelihood``, that returns the extra term.

This can then be recognised and applied in a Colibri fit by adding the following
code to a fit runcard:

.. code-block:: yaml

    external_loglikelihood:
        lh_external_loglikelihood:
            path: ../les_houches_example/lh_external_loglikelihood.py

Note that:

* The ``lh_external_loglikelihood:`` key matches the name of the class defined in the script.

* The ``path`` to the new python script needs to be specified.

