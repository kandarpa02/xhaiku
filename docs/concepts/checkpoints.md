---
title: Checkpoints
description: The checkpoint format and serialization behavior.
---

# Checkpoints

`Checkpoint` is a dataclass that stores the state needed to resume a training
run. It is also the return value of `trainer`.

## Fields

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `params` | `PyTree` | required | Model parameters. |
| `optimizer_state` | `PyTree or None` | `None` | Optimizer state, including schedule counters. |
| `step` | `int` | `0` | Global training step. |
| `epoch` | `int` | `0` | Current epoch. |
| `extras` | `dict` | `{}` | Application-specific data, including metrics history. |
| `metadata` | `dict` | `{}` | Descriptive metadata. |

## Methods

### `update(**kwargs)`

Updates selected fields in place. The method is keyword-only and only updates
the arguments you pass.

```python
checkpoint.update(
    params=new_params,
    optimizer_state=new_optimizer_state,
    step=1001,
    epoch=5,
)
```

Supported fields are `params`, `optimizer_state`, `step`, `epoch`, and `extras`.
`metadata` is not accepted by `update`.

### `to_dict()`

Returns a shallow dictionary of the checkpoint fields. Pytrees such as the
optimizer state are kept as-is so their exact structure and types survive
pickling.

```python
state = checkpoint.to_dict()
```

### `save(directory, *, prefix="epoch")`

Writes a compressed zip archive and returns the path:

```python
path = checkpoint.save("./checkpoints")
# Path("./checkpoints/epoch_0005.zip") when checkpoint.epoch == 5

step_path = checkpoint.save("./checkpoints", prefix="step")
# Path("./checkpoints/step_00001000.zip") when checkpoint.step == 1000
```

The directory is created if it does not exist. Saving two checkpoints with the
same prefix and same epoch or step overwrites the earlier file. The trainer
uses step-based names for scheduled saves so multiple saves within one epoch
do not collide.

### `load(path)` (classmethod)

Reads a checkpoint archive and returns a new `Checkpoint`:

```python
restored = Checkpoint.load("./checkpoints/epoch_0005.zip")
```

Archives created before schedule state was consolidated into
`optimizer_state` may contain a `scheduler_state` entry. It is ignored on load,
so older checkpoints remain readable.

## File format

A checkpoint is a ZIP archive containing one entry named `checkpoint.bin`:

```text
epoch_0005.zip
└── checkpoint.bin   # pickle.dumps(checkpoint.to_dict())
```

The payload is a Python pickle of the checkpoint dictionary. JAX arrays and
other PyTree values are preserved by pickle.

!!! warning "Only load trusted checkpoints"

    `Checkpoint.load` uses `pickle.loads`. Never load a checkpoint from an
    untrusted source; a malicious pickle can execute arbitrary code during
    deserialization.

## How the trainer uses checkpoints

The trainer reads:

- `checkpoint.params`
- `checkpoint.optimizer_state` (or initializes it from the optimizer)
- `checkpoint.epoch`
- `checkpoint.step`
- `checkpoint.extras["metrics_history"]`

It does not read or preserve arbitrary `extras` or `metadata`. The returned
checkpoint contains:

```python
Checkpoint(
    params=params,
    optimizer_state=opt_state,
    step=global_step,
    epoch=config.num_epochs,
    extras={
        "config": {
            "num_epochs": config.num_epochs,
            "log_interval": config.log_interval,
            "save_strategy": config.save_strategy,
        },
        "metrics_history": metrics_history,
    },
    metadata={
        "timestamp": ...,
        "training_completed": True,
    },
)
```

Intermediate checkpoints saved during training also include the latest
training and validation loss in `metadata`.

## Resuming

```python
restored = Checkpoint.load("./checkpoints/step_00000003.zip")
config = TrainConfig(num_epochs=10, checkpoint_dir="./checkpoints")

result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=restored,
    config=config,
    metrics=metrics,
)
```

`num_epochs` is the total target epoch count, so this example runs epochs 4
through 10. `train_loader` and `val_loader` are iterables of batches (for
example, lists), because the trainer iterates them directly each epoch.
