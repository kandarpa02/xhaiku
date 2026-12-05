---
title: Model transformation
description: How transform initializes Haiku modules and returns a Bucket.
---

# Model transformation

`transform` is the bridge between a Haiku module class and a callable model
with initialized parameters.

## Signature

```python
transform(
    rng: rngtype,
    input_shape: Sequence[int],
    dtype: d_type = None,
) -> Callable[[haiku_model], Bucket]
```

| Parameter | Type | Description |
| --- | --- | --- |
| `rng` | `jax.Array` | Random key used to initialize parameters. |
| `input_shape` | `Sequence[int]` | Shape of the dummy input passed to the module. |
| `dtype` | `jnp.dtype` or `None` | Optional dtype for the dummy input. `None` uses the JAX default. |

`transform` raises `ValueError` if `rng` is not a `jax.Array`.

## What happens inside

For a module class `M`:

```python
def f(x):
    return M()(x)

func = hk.transform(f)
dummy_input = jnp.zeros(shape=input_shape, dtype=dtype)
params = func.init(rng, dummy_input)
forward = lambda x, params, rng_key=None: func.apply(params, rng_key, x)
return Bucket(params, forward)
```

This means:

1. The module is constructed with no constructor arguments.
2. Parameters are initialized from `rng` and a dummy input of exactly
   `input_shape`.
3. The returned `Bucket.forward` applies the transformed function with the
   supplied parameters.

## Choosing `input_shape`

`input_shape` is used verbatim as the shape of the dummy input. It is not
automatically expanded with a batch dimension.

- For a module that only uses `hk.Linear`, `(784,)` and `(1, 784)` both work
  because `Linear` operates on the last axis.
- For a module that uses batch-dependent layers such as batch normalization,
  include the leading batch dimension in `input_shape`, for example
  `(1, 784)`.
- The dummy input is used only for initialization and is not retained.

## The `Bucket` object

```python
@dataclass
class Bucket:
    params: PyTree
    forward: Callable
```

`params` is the initialized parameter PyTree. `forward` has the effective
signature:

```python
forward(x, params, rng_key=None)
```

Call it with parameters as a keyword:

```python
output = model.forward(x, params=model.params)
```

## Randomness in the forward pass

The apply function passes `rng_key` through to `hk.transform(...).apply`. The
default is `None`, which is appropriate for deterministic modules.

Modules that use random operations, such as dropout, need an RNG key. Because
your loss function owns the model invocation, supply and manage keys there:

```python
def train_fn(params, batch, *, is_training=True):
    x, y = batch
    key = jax.random.fold_in(jax.random.PRNGKey(0), x.shape[0])
    logits = model.forward(x, params=params, rng_key=key)
    return compute_loss(logits, y)
```

For serious stochastic training, manage the key explicitly and update it
between steps rather than reusing a constant key. A Python branch such as
`if is_training:` must be configured through `{train_fn: "is_training"}` when
using the trainer. Plain callables have no static arguments by default.

## Example

```python
import jax
import jax.numpy as jnp
import haiku as hk

from xhaiku import transform


class MLP(hk.Module):
    def __call__(self, x):
        x = hk.Linear(64)(x)
        x = jax.nn.relu(x)
        return hk.Linear(10)(x)


rng = jax.random.PRNGKey(7)
setup = transform(rng, input_shape=(1, 32), dtype=jnp.float32)
model = setup(MLP)

x = jnp.ones((8, 32))
logits = model.forward(x, params=model.params)
print(logits.shape)  # (8, 10)
```

## Common mistakes

**Passing a Python integer instead of a JAX key**

```python
transform(42, input_shape=(1, 32))  # ValueError
```

Use `jax.random.PRNGKey(42)` instead.

**Forgetting a batch dimension for batch-dependent layers**

If initialization fails with a shape error involving a batch axis, include the
batch dimension in `input_shape`.

**Calling `forward` positionally in the wrong order**

The signature is `forward(x, params, rng_key=None)`. Prefer
`model.forward(x, params=model.params)`.
