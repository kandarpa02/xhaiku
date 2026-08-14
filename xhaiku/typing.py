from typing import Type, Callable, Union, TypeAlias
import haiku as hk
import jax 
import jax.numpy as jnp

Transformed = Union[Callable, dict[jax.Array]]
haiku_model = Type[hk.Module]
rngtype = jax.Array
d_type = jnp.dtype|None

PyTree: TypeAlias = (
    jax.Array
    | dict[str, "PyTree"]
    | list["PyTree"]
    | tuple["PyTree", ...]
)