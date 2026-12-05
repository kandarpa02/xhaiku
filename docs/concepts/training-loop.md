---
title: Training loop
description: The exact behavior of the xhaiku trainer.
---

# Training loop

`trainer` accepts a training function that owns the model invocation, an
optimizer, one or two dataloaders, an initial checkpoint, and optional metrics.
An optional validation function separates train-only behavior from evaluation.

## Signature

```python
trainer(
    train_fn: Callable | dict[Callable, str | Iterable[str]],
    optimizer,
    dataloaders: List[Iterable],
    checkpoint: Checkpoint,
    config: Optional[TrainConfig] = None,
    metrics: Optional[List[Metric]] = None,
    val_fn: Optional[Callable | dict[Callable, str | Iterable[str]]] = None,
    train_static_kwargs=None,
    val_static_kwargs=None,
) -> Checkpoint
```

| Parameter | Contract |
| --- | --- |
| `train_fn` | Callable `(params, batch)` or `{callable: static_names}`. Plain callables have no static arguments by default. |
| `val_fn` | Optional validation callable or mapping. A separate function has no static arguments by default; omission reuses `train_fn` and its configuration. |
| `train_static_kwargs` | Additional static training argument values. |
| `val_static_kwargs` | Additional static validation argument values. |
| `optimizer` | Object with `.init(params)` and `.update(grads, opt_state, params)`. |
| `dataloaders` | `[train_loader, val_loader]`. The first is required; the second is optional. Each loader is an **iterable** of batches, not a function. The trainer iterates it once per epoch. |
| `checkpoint` | Initial `Checkpoint`. Must contain `params`; `optimizer_state` is initialized from the optimizer if missing. |
| `config` | `TrainConfig`. Defaults to `TrainConfig()`. |
| `metrics` | Optional list of `Metric` instances. Defaults to an empty list. |

`trainer` raises `ValueError` if `dataloaders` is empty or if `checkpoint` is
`None`.

!!! warning "Dataloaders are iterables, not loader functions"

    The trainer iterates each loader directly (`for batch in loader:`).
    `xhaiku.data.NumpyDataLoader` is the recommended re-iterable loader. A
    loader function raises `TypeError: 'function' object is not iterable`, and
    a generator object is exhausted after a single epoch.

## Loop order

The implementation follows this order:

```python
if config is None:
    config = TrainConfig()

train_loader = dataloaders[0]
val_loader = dataloaders[1] if len(dataloaders) > 1 else None

train_step = jax.jit(train_step, static_argnames=train_names)
eval_step = jax.jit(eval_step, static_argnames=val_names)

params = checkpoint.params
opt_state = checkpoint.optimizer_state or optimizer.init(params)
global_step = checkpoint.step
metrics_history = checkpoint.extras.get("metrics_history", [])

for epoch in range(checkpoint.epoch, config.num_epochs):
    reset every metric

    for step, batch in enumerate(train_loader):
        params, opt_state, loss, predictions = train_step(
            params, opt_state, batch, is_training=True
        )
        update metrics from predictions and targets
        global_step += 1
        log every config.log_interval steps

    compute average training loss
    record train metrics
    if val_loader is not None:
        reset every metric
        for batch in val_loader:
            loss, predictions = eval_step(
                params, batch, is_training=False
            )
            update metrics
        compute average validation loss
        record validation metrics

    append the epoch record to metrics_history
    if checkpoint_dir is set and epoch + 1 is divisible by checkpoint_interval:
        save a checkpoint

return final checkpoint
```

## Batch formats

Metrics are updated only when the trainer can find inputs and targets in a
batch. Two formats are recognized:

=== "Tuple or list"

    ```python
    train_loader = [(x, y) for _ in range(100)]
    ```

=== "Dictionary"

    ```python
    train_loader = [{"x": x, "y": y} for _ in range(100)]
    ```

A tuple or list must have at least two elements. The first is treated as `x`
and the second as `y`. To use metrics, return predictions as auxiliary loss
output:

```python
def train_fn(params, batch, *, is_training=True):
    x, y = batch
    logits = model.forward(x, params=params)
    loss = compute_loss(logits, y)
    return loss, {"predictions": logits}
```

The same forward pass supplies both gradients and metric predictions; the
trainer does not invoke the model a second time for metrics. A scalar-only loss
is supported when no metrics are requested.

## Static loss arguments and JIT

The training step includes the forward pass, backward pass, optimizer update,
and parameter update in one JIT compilation. Evaluation uses a separate JIT
compiled step without gradients or optimizer updates.

Static names are attached directly to a function with a one-entry mapping. A
plain callable has no static arguments. To specialize `is_training`, pass:

```python
trainer(
    {train_fn: "is_training"},
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
)
```

The trainer supplies `True` during training and `False` during validation when
that name is configured. Your function can branch on it safely:

```python
def train_fn(params, batch, *, is_training=True):
    if is_training:
        return training_loss(params, batch)
    return evaluation_loss(params, batch)
```

Additional static values are supplied through the corresponding kwargs mapping:

```python
trainer(
    {train_fn: ["is_training", "use_remat"]},
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    train_static_kwargs={"use_remat": True},
)
```

Static arguments should have a small number of possible values; JAX compiles a
separate specialization for each distinct static value. Pass the function
directly, without a mapping, when you want no static arguments.

### Separate training and validation functions

Use `val_fn` when training and evaluation have different behavior. This avoids
leaking a training-only default into validation:

```python
def train_fn(params, batch):
    x, y = batch
    logits = model.forward(x, params=params, is_training=True)
    loss = compute_loss(logits, y)
    return loss, {"predictions": logits}


def val_fn(params, batch):
    x, y = batch
    logits = model.forward(x, params=params, is_training=False)
    loss = compute_loss(logits, y)
    return loss, {"predictions": logits}


result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    val_fn=val_fn,
    train_static_kwargs=None,
    val_static_kwargs=None,
)
```

Static options can differ completely between the two functions:

```python
result = trainer(
    {train_fn: ["is_training", "use_remat"]},
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    val_fn={val_fn: ["deterministic"]},
    train_static_kwargs={"use_remat": True},
    val_static_kwargs={"deterministic": True},
)
```

When `val_fn` is omitted, `train_fn` and its static configuration are reused
for both phases. The trainer supplies `is_training=False` during validation
when that argument is configured. A separate plain `val_fn` has no static
arguments by default. Use `{val_fn: [...]}` to configure validation explicitly,
and `val_static_kwargs` for additional values.

## Optimizer contract

The trainer calls:

```python
updates, opt_state = optimizer.update(grads, opt_state, params)
params = jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
```

This matches Optax's update convention. The trainer does not call
`optax.apply_updates`; it adds the update PyTree directly. It also does not
perform gradient clipping, accumulation, or mixed-precision scaling unless
those behaviors are part of the optimizer you pass in.

## Epoch and step semantics

- `checkpoint.epoch` is the starting epoch. The loop runs from that value up to
  `config.num_epochs - 1`.
- `config.num_epochs` is the **total target epoch count**, not the number of
  additional epochs.
- If `checkpoint.epoch` is `3` and `config.num_epochs` is `10`, the loop runs
  seven epochs.
- `global_step` starts at `checkpoint.step` and increments once per training
  batch.
- The final checkpoint sets `epoch=config.num_epochs`.

## Logging

The trainer prints:

- A banner with the start time, target epoch count, starting epoch and step,
  and tracked metric names.
- A per-step line every `config.log_interval` steps **when it is set to a
  positive integer**, showing the average loss over that interval and metrics.
- A per-epoch summary with training loss, optional validation loss, metric
  values, elapsed time, and a timestamp.
- A checkpoint path after each save.
- A completion banner with the total step count.

By default, `log_interval=None`, so no per-step lines are printed. Epoch
summaries still appear. Set a positive integer to enable step logs:

```python
config = TrainConfig(num_epochs=5, log_interval=10)
```

Set `show_progress=True` (the default) to display a tqdm progress bar per
training epoch. The bar shows completed batches, loss, and metrics when
available. Unknown-length loaders show a batch counter instead of a percentage.
Use `show_progress=False` to disable rendering in scripts, tests, or CI.

`log_interval` must be `None` or a positive integer, and
`checkpoint_interval` must be a positive integer.

## What the trainer does not do

- It does not shuffle, batch, prefetch, or otherwise manage data itself. Use
  `xhaiku.data.NumpyDataLoader` for a Grain-backed data pipeline.
- It does not create optimizers or learning-rate schedules.
- It does not apply `checkpoint.scheduler_state`; it only carries it into saved
  checkpoints.
- It does not perform early stopping or best-model selection.
- It does not preserve arbitrary `checkpoint.extras` or
  `checkpoint.metadata` in the returned checkpoint.
- It does not manage model RNG keys; your loss function owns the model call.

## Data pipeline integration

Use `xhaiku.data.NumpyDataLoader` for Grain-backed NumPy, NPY, and NPZ data.
The loader handles lazy reads, deterministic epoch shuffling, batching,
host-side transforms, and prefetching. Its `.jax_map()` method JIT-compiles
pure numerical batch functions; the Python iterator and file I/O are not JIT
compiled. See [Data loading](../guides/data-loading.md).

## Distributed training

`distributed_trainer` has the same broad parameter list plus a `strategy`
argument, but it is not implemented. Calling it raises
`NotImplementedError`. Use `trainer` for single-process training.
