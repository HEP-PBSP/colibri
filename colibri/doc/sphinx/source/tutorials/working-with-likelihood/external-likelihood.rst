.. _external-likelihood:

===================================
Implementing an External Likelihood
===================================

In some cases, you may want to add an extra term to the :ref:`likelihood function <likelihood>`,
for example to impose some form of regularisation.

In Colibri, this can be done by defining an external likelihood script, which must
define a **class** for the extra likelihood term, and a **method** that returns the
likelihood.

TO DO: Add specific example from the wmin model.