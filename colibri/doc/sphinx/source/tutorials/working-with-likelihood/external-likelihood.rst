.. _external-likelihood:

#######################################
Implementing an External log-Likelihood
#######################################

In some cases, you may want to add an extra term to the :ref:`log-likelihood function <likelihood>`,
for example to impose some form of regularisation.

In Colibri, this can be done by defining an external log-likelihood script, which must
define a **class** for the extra log-likelihood term, and a **method** that returns the
log-likelihood.

**************************************************
Example: Tikhonov Regularisation on a Linear Model
**************************************************

In this example, we look at implementing a regularising term to the log-likelihood for a
:ref:`linear model <linear-model>`. Specifically, we apply second order Tikhonov
regularisation :cite:`Aster2013`, which involves adding the following term to the
:math:`\chi^2`:

.. math::
    :label: eq-L2-regularisation

    -\frac{1}{2} \lambda_{tik}^2 |L_2\mathbf{f}|^2

where :math:`L_2` is a *roughening matrix*, defined as

.. math::
    :label: eq-L2-matrix

    L_2 =
    \begin{bmatrix}
        1 & -2 & 1 &  \\
          & 1 & -2 & 1 \\
          &   & \ddots & \ddots & \ddots \\
          &   &        & 1 & -2 & 1
    \end{bmatrix}.


This extra term can be added to the native log-likelihood in Colibri by including
a python script as the following, which we call ``tikhonov_regularisation.py``.

.. code-block:: python

    """
    wmin.tikhonov_regularisation.py

    This module is an example implementation of the Tikhonov regularisation as an external log-likelihood.

    """

    import numpy as np
    import jax.numpy as jnp


    def _second_order_roughening_matrix(FIT_XGRID):
                """
                Builds the block-diagonal (per flavour) second-order roughening matrix
                L_grid acting on a flattened (n_fl, len(FIT_XGRID)) PDF grid.

                Parameters
                ----------
                FIT_XGRID : array-like
                    The (possibly non-uniform) x-grid, length Nx.

                Returns
                -------
                np.ndarray of shape (Nx - 2, Nx)
                """
                x = np.asarray(FIT_XGRID, dtype=float)
                n_x = len(x)

                if n_x < 3:
                    raise ValueError("FIT_XGRID must have at least 3 points for a second-order penalty.")

                L2 = np.zeros((n_x - 2, n_x))
                for i in range(1, n_x - 1):
                    h_minus = x[i] - x[i - 1]
                    h_plus = x[i + 1] - x[i]
                    L2[i - 1, i - 1] = 2.0 / (h_minus * (h_minus + h_plus))
                    L2[i - 1, i] = -2.0 / (h_minus * h_plus)
                    L2[i - 1, i + 1] = 2.0 / (h_plus * (h_minus + h_plus))

                return L2

    class tikhonov_regularisation:
        def __init__(self, l2_lambda, FIT_XGRID):
            self.l2_lambda = l2_lambda
            self.L2 = jnp.asarray(_second_order_roughening_matrix(FIT_XGRID)) # (Nx-2, Nx)


        def compute_loglikelihood(self, pdf, predictions=None):
            """
            Parameters
            ----------
            pdf: jnp.ndarray
                PDF grid of shape (Nfl, Nx).

            Returns
            -------
            jnp.ndarray
                Array of shape (Nfl,)
            """
            rough = pdf @ self.L2.T  # (Nfl, Nx-2)
            return -0.5 * self.l2_lambda**2 * jnp.sum(rough**2, axis=(-2, -1))


Note that this script includes:

* a **class** called ``tikhonov_regularisation``, which defines the extra term,
* a **method**, ``compute_loglikelihood``, that returns the extra term.

This can then be recognised and applied in a Colibri fit by adding the following
code to a fit runcard:

.. code-block:: yaml

    external_loglikelihood:
        tikhonov_regularisation:
            path: ../../tikhonov_regularisation.py
            l2_lambda: 1.1e-9

Note that:

* The ``tikhonov_regularisation`` key matches the name of the class defined in the script.

* The ``path`` to the new python script needs to be specified.

* The ``l2_lambda`` term specifies the strength of the regularisation, i.e.,
  the value of :math:`\lambda_{tik}^2` in Eq. :eq:`eq-L2-regularisation`.
  Any keys specific to the extra term, such as this one, need to be specified
  in the ``tikhonov_regularisation.py`` script.

