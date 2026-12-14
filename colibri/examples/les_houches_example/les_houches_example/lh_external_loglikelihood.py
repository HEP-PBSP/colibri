"""
lh_external_loglikelihood.py

Example implementation of an external loglikelihood for the Les Houches model in Colibri.
"""

import numpy as np
import jax.numpy as jnp


class lh_external_loglikelihood:
    """
    This class defines an external log-likelihood term equal to
    -0.01|f|^2,
    which is added to the native log-likelihood function defined in Colibri.
    """

    def compute_loglikelihood(self, pdf, predictions=None):
        """
        This function computes and returns the extra term to be added to the log-likelihood.
        A compute_loglikelihood function is required by all external log-likelihood scripts in Colibri.

        Parameters
        ----------
        pdf: jnp.ndarray
            PDF grid of shape (Nfl, Nx).


        Returns
        -------
        jnp.ndarray
            Scalar
        """

        return -0.01 * jnp.sum(pdf**2)
