---
title: Training a model
description: Build a train and validation loop with xhaiku.
---

# Training a model

This guide builds a complete training run with separate training and validation
loaders, accuracy tracking, and per-epoch checkpoints.

## 1. Define the model

```python
import jax
import jax.numpy as jnp
import haiku as hk
import optax

from xhaiku import transform
from xhaiku.training_tools import Accuracy, Checkpoint, TrainConfig, trainer


class MLP(hk.Module):
    def __call__(self, x):
        x = hk.Linear(256)(x)
        x = jax.nn.relu(x)
        x = hk.Linear(128)(x)
        x = jax.nn.relu(x)
        return hk.Linear(10)(x)
```

## 2. Initialize the model

```python
rng = jax.random.PRNGKey(42)
model = transform(rng, input_shape=(1, 784))(MLP)
```

`input_shape` is the exact shape of the dummy input used for initialization.
The leading `1` is a batch dimension.

## 3. Write the loss function

```python
def loss_fn(params, batch, apply_fn):
    x, y = batch
    logits = apply_fn(x, params=params)
    return jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )
```

The trainer calls `loss_fn(params, batch, apply_fn)` for both training and
validation.

## 4. Create dataloaders

A dataloader is an iterable of batches. The trainer iterates it directly once
per epoch, so it must be re-iterable. Materialize generated batches as a list.

```python
def make_batches(steps, seed):
    for step in range(steps):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), step)
        x = jax.random.normal(key, (32, 784))
        y = jax.random.randint(
            jax.random.fold_in(key, 1),
            (32,),
            minval=0,
            maxval=10,
        )
        yield x, y


train_loader = list(make_batches(50, seed=1))
val_loader = list(make_batches(10, seed=2))
```

!!! warning "Do not pass a loader function"

    The trainer iterates each loader directly. Passing a function raises
    `TypeError: 'function' object is not iterable`. A generator object is
    exhausted after one epoch, so wrap it in `list(...)` or use another
    re-iterable container.

Use the tuple form `(x, y)` or a dictionary with `"x"` and `"y"` keys so the
trainer can update metrics.

## 5. Create the optimizer and initial checkpoint

```python
optimizer = optax.adam(learning_rate=1e-3)

initial_checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
)
```

If `optimizer_state` is omitted, the trainer initializes it with
`optimizer.init(params)`.

## 6. Configure the loop

```python
config = TrainConfig(
    num_epochs=5,
    log_interval=10,
    checkpoint_interval=1,
    checkpoint_dir="./checkpoints",
)
```

| Field | Meaning |
| --- | --- |
| `num_epochs` | Total target epoch count. |
| `log_interval` | Print a step log every N training batches. |
| `checkpoint_interval` | Save every N epochs. Only used when `checkpoint_dir` is set. |
| `checkpoint_dir` | Directory for `epoch_XXXX.zip` files. |

Both interval values must be positive.

## 7. Train

```python
result = trainer(
    model.forward,
    loss_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy(name="accuracy")],
)
```

The trainer JIT-compiles `model.forward`, computes gradients with
`jax.value_and_grad`, applies the optimizer updates, and evaluates validation
after every training epoch.

## 8. Inspect the history

```python
for row in result.extras["metrics_history"]:
    print(
        f"epoch={row['epoch']} "
        f"train_loss={row['train_loss']:.4f} "
        f"val_loss={row['val_loss']:.4f} "
        f"train_accuracy={row['train_accuracy']:.4f} "
        f"val_accuracy={row['val_accuracy']:.4f}"
    )
```

The returned checkpoint also contains the final `params`, `optimizer_state`,
`step`, and `epoch`.

## Training without validation

Pass a single loader:

```python
result = trainer(
    model.forward,
    loss_fn,
    optimizer,
    [train_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy(name="accuracy")],
)
```

In this case `val_loss` is `None` and no `val_*` metric keys are added to the
history.

## Training without checkpoints

Leave `checkpoint_dir` as `None`:

```python
config = TrainConfig(num_epochs=5)
```

The trainer still returns the final checkpoint in memory, but writes nothing to
disk.

## Notes on data pipelines

xhaiku does not provide batching, shuffling, prefetching, or dataset abstractions.
Those responsibilities belong to your loader. The only requirements are:

1. The loader is an iterable of batches, not a function.
2. It can be iterated once per epoch, so prefer a list over a one-shot
   generator.
3. Each batch is a tuple/list of at least two items or a dict with `"x"` and
   `"y"` keys if you want metrics to update.
4. The loader contains at least one batch per epoch.
