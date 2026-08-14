import haiku as hk
import jax
from typing import Type, Callable
from dataclasses import dataclass
from collections.abc import Sequence
import jax.numpy as jnp
from .typing import *

@dataclass
class Bucket:
    params: PyTree
    forward: Callable

def transform(
    rng: rngtype,
    input_shape: Sequence[int],
    dtype: d_type = None,
) -> Callable:
    """Create and initialize a Haiku model transformation.

    This function provides a small wrapper around :func:`haiku.transform`.
    Given a random key and an expected input shape, it constructs the model,
    initializes its parameters using a dummy input, and returns a setup function
    that can be used to create an initialized :class:`Bucket`.

    The returned setup function accepts a Haiku module class or callable.
    The module is instantiated internally, transformed with
    :func:`haiku.transform`, and initialized using an array of zeros with
    the requested shape and dtype.

    Args:
        rng: JAX random key used to initialize the model parameters.
        input_shape: Shape of the dummy input used during parameter
            initialization.
        dtype: Optional dtype of the dummy input. If ``None``, JAX chooses
            the default dtype for the created array.

    Returns:
        A callable (setup function) that accepts a Haiku module class and 
        returns a :class:`Bucket` containing the initialized parameters and 
        a forward function for applying the transformed model.

    Raises:
        ValueError: If ``rng`` is not a JAX array of the expected type.

    Example:
        >>> rng = jax.random.PRNGKey(0)
        >>> init = transform(rng, input_shape=(32, 128))
        >>> model = init(MyModel)  # Returns Bucket with .params and .forward
        >>> output = model.forward(x, params=model.params)

    Note:
        Parameter initialization depends on ``input_shape`` and ``dtype``.
        The dummy input is used only for initialization and is not retained
        by the returned model.
    """
    
    if not isinstance(rng, jax.Array):
        raise ValueError(f"'rng' has to be jax.Array, but found '{type(rng)}'")


    def _model_setup(module: haiku_model):
        def f(x):
            return module()(x)
        func = hk.transform(f)

        dummy_input = jnp.zeros(shape=input_shape, dtype=dtype)
        params = func.init(rng, dummy_input)
        # Apply function with optional RNG (None for deterministic inference)
        apply = lambda x, params, rng_key=None: func.apply(params, rng_key, x)
        base_module = Bucket(params, apply)
        return base_module

    return _model_setup

