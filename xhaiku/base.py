from abc import ABC
import haiku as hk
import jax
from typing import Type
from functools import partial
from collections.abc import Sequence
import jax.numpy as jnp

class ModelBox(hk.Module):
    def __init__(self, name = None):
        super().__init__(name)
        pass

haiku_model = Type[hk.Module]
rngtype = jax.Array
d_type = jnp.dtype|None

def model(rng:rngtype, input_shape:Sequence[int], dtype:d_type=None):
    if not isinstance(rng, rngtype):
        raise ValueError(f"'rng' has to be jax.Array, but found '{type(rng)}'")

    base_module = lambda _:None

    def _model_setup(module:haiku_model):
        nonlocal base_module
        def f(*args):
            return module()(*args)
        func = hk.transform(f)

        dummy_input = jnp.zeros(shape=input_shape, dtype=dtype)
        params = func.init(rng, dummy_input)
        apply = lambda *args, params:func.apply(params, rng, *args)
        base_module.params = params
        base_module.forward = apply
        return base_module

    return _model_setup