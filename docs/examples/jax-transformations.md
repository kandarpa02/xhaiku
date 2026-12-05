---
title: JAX transformations
description: Use jax.jit, jax.vmap, and jax.grad with a Bucket.
---

# JAX transformations

`Bucket.forward` is an ordinary Python callable, so it composes with JAX
transformations. The important detail is that `params` is an explicit argument.

## Setup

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


rng = jax.random.PRNGKey(0)
model = transform(rng, input_shape=(1, 32))(MLP)
```

## JIT compilation

```python
@jax.jit
def predict(params, x):
    return model.forward(x, params=params)


logits = predict(model.params, jnp.ones((8, 32)))
```

The trainer already JIT-compiles `model.forward` internally. Use your own
`jax.jit` wrapper when you need a separately compiled prediction function.

## Vectorization

```python
def single_example_loss(params, x, y):
    logits = model.forward(x, params=params)
    log_probs = jax.nn.log_softmax(logits)
    return -log_probs[y]


per_example_loss = jax.vmap(
    single_example_loss,
    in_axes=(None, 0, 0),
)

x = jnp.ones((8, 32))
y = jnp.zeros((8,), dtype=jnp.int32)
losses = per_example_loss(model.params, x, y)
print(losses.shape)  # (8,)
```

`in_axes=(None, 0, 0)` keeps parameters shared and maps over the batch axis of
`x` and `y`.

## Gradients

```python
def batch_loss(params, x, y):
    logits = model.forward(x, params=params)
    return jnp.mean(
        jax.nn.log_softmax(logits)[jnp.arange(y.shape[0]), y] * -1
    )


loss, grads = jax.value_and_grad(batch_loss)(model.params, x, y)
print(loss)
print(jax.tree_util.tree_structure(grads))
```

## Combining transformations

```python
@jax.jit
def evaluate(params, x, y):
    def train_fn(p):
        logits = model.forward(x, params=p)
        return jnp.mean(
            jax.nn.log_softmax(logits)[jnp.arange(y.shape[0]), y] * -1
        )

    return train_fn(params), jax.grad(train_fn)(params)


loss, grads = evaluate(model.params, x, y)
```

## Notes

- Pass `params` explicitly. Avoid closing over `model.params` inside a jitted
  function unless you intentionally want it treated as a constant.
- If your model uses random layers, pass an explicit `rng_key` and manage key
  updates outside the jitted function.
- `jax.vmap` maps over leading axes. Keep parameters in `in_axes=None` so the
  same parameters are used for every example.
