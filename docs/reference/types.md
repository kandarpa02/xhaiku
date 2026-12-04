---
title: Type system
description: Type aliases provided by xhaiku.typing.
---

# Type system

The aliases in `xhaiku.typing` make annotations shorter and more consistent
with JAX and Haiku.

```python
from xhaiku.typing import PyTree, Transformed, d_type, haiku_model, rngtype
```

## Aliases

| Alias | Definition | Use |
| --- | --- | --- |
| `Transformed` | `Union[Callable, dict[jax.Array]]` | A transformed function or a parameter dictionary. |
| `haiku_model` | `Type[hk.Module]` | A Haiku module class, not an instance. |
| `rngtype` | `jax.Array` | A JAX random key. |
| `d_type` | `jnp.dtype or None` | An optional JAX dtype. |
| `PyTree` | Recursive union | Arrays, dictionaries, lists, and tuples of arrays. |

## `PyTree`

```python
PyTree: TypeAlias = (
    jax.Array
    | dict[str, "PyTree"]
    | list["PyTree"]
    | tuple["PyTree", ...]
)
```

This covers the common JAX parameter structures. It is a type alias, not a
runtime validator.

## `haiku_model`

```python
haiku_model = Type[hk.Module]
```

Use it for functions that accept a module class:

```python
from xhaiku.typing import haiku_model


def build(module: haiku_model):
    return transform(jax.random.PRNGKey(0), input_shape=(1, 32))(module)
```

## `rngtype`

```python
rngtype = jax.Array
```

`jax.random.PRNGKey` and `jax.random.key` both return JAX arrays.

## `d_type`

```python
d_type = jnp.dtype | None
```

Use `None` to let JAX choose the default dtype for the dummy input.

## `Transformed`

```python
Transformed = Union[Callable, dict[jax.Array]]
```

This is a convenience alias for values that may be either a callable or a
parameter mapping. xhaiku's `Bucket` stores parameters and a callable
separately, so `Transformed` is not used in the public signatures of
`transform` or `trainer`.

## Python version

The aliases use PEP 604 union syntax (`X | None`), which requires Python 3.10
or newer. The pinned JAX and NumPy releases require Python 3.11 or newer.
