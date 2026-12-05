---
title: Training loop
description: The exact behavior of the xhaiku trainer.
---

# Training loop

`trainer` is the high-level training loop. It accepts a model apply function, a
loss function, an optimizer, one or two dataloaders, an initial checkpoint, and
optional metrics.

## Signature

```python
trainer(
    model_apply: Callable,
    loss_fn: Callable,
    optimizer,
    dataloaders: List[Iterable],
    checkpoint: Checkpoint,
    config: Optional[TrainConfig] = None,
    metrics: Optional[List[Metric]] = None,
) -> Checkpoint
```

| Parameter | Contract |
| --- | --- |
| `model_apply` | Callable `(x, params=...) -> output`. The trainer wraps it with `jax.jit`. |
| `loss_fn` | Callable `(params, batch, apply_fn) -> scalar loss`. |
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

apply_fn_jitted = jax.jit(model_apply)

params = checkpoint.params
opt_state = checkpoint.optimizer_state or optimizer.init(params)
global_step = checkpoint.step
metrics_history = checkpoint.extras.get("metrics_history", [])

for epoch in range(checkpoint.epoch, config.num_epochs):
    reset every metric

    for step, batch in enumerate(train_loader):
        loss, grads = jax.value_and_grad(compute_loss)(params, batch)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = tree_map(lambda p, u: p + u, params, updates)
        update metrics from predictions and targets
        global_step += 1
        log every config.log_interval steps

    compute average training loss
    record train metrics
    if val_loader is not None:
        reset every metric
        for batch in val_loader:
            compute loss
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
and the second as `y`. If the batch has another shape, the loss still runs, but
metrics are not updated.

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
- A per-step line every `config.log_interval` steps, showing the average loss
  over that interval and current metric values.
- An epoch summary with training loss, optional validation loss, metric values,
  elapsed time, and a timestamp.
- A checkpoint path after each save.
- A completion banner with the total step count.

`log_interval` and `checkpoint_interval` must be positive integers. A value of
`0` causes a modulo-by-zero error.

## What the trainer does not do

- It does not shuffle, batch, prefetch, or otherwise manage data itself. Use
  `xhaiku.data.NumpyDataLoader` for a Grain-backed data pipeline.
- It does not create optimizers or learning-rate schedules.
- It does not apply `checkpoint.scheduler_state`; it only carries it into saved
  checkpoints.
- It does not perform early stopping or best-model selection.
- It does not preserve arbitrary `checkpoint.extras` or
  `checkpoint.metadata` in the returned checkpoint.
- It does not pass an RNG key to `model_apply`.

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
