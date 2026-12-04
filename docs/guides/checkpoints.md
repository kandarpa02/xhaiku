---
title: Checkpoint management
description: Save, load, update, and inspect xhaiku checkpoints.
---

# Checkpoint management

`Checkpoint` stores parameters, optimizer state, scheduler state, progress, and
arbitrary application data.

## Create a checkpoint

```python
from xhaiku.training_tools import Checkpoint

checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
    scheduler_state={"step": 0},
    step=0,
    epoch=0,
    extras={"run_name": "mlp-baseline"},
    metadata={"model_version": "v1"},
)
```

## Save

```python
path = checkpoint.save("./checkpoints")
print(path)
# checkpoints\epoch_0000.zip on Windows
# checkpoints/epoch_0000.zip on macOS/Linux
```

`save` creates the directory if needed and returns a `pathlib.Path`.

The filename uses the checkpoint's epoch:

```text
epoch_0000.zip
epoch_0001.zip
epoch_0002.zip
```

Saving the same epoch again overwrites the existing archive.

## Load

```python
from xhaiku.training_tools import Checkpoint

restored = Checkpoint.load("./checkpoints/epoch_0002.zip")
print(restored.epoch)
print(restored.step)
print(restored.extras)
```

## Update

`update` is keyword-only and changes only the fields you provide:

```python
checkpoint.update(
    params=new_params,
    optimizer_state=new_optimizer_state,
    scheduler_state=new_scheduler_state,
    step=1001,
    epoch=5,
    extras={"metrics_history": history},
)
```

`metadata` is not supported by `update`; assign it directly if needed:

```python
checkpoint.metadata["note"] = "manually updated"
```

## Convert to a dictionary

```python
state = checkpoint.to_dict()
```

This uses `dataclasses.asdict` and recursively converts dataclass fields.

## Inspect the archive

A checkpoint is a ZIP file with a single `checkpoint.bin` entry:

```python
import zipfile

with zipfile.ZipFile("./checkpoints/epoch_0002.zip") as archive:
    print(archive.namelist())
    payload = archive.read("checkpoint.bin")
```

The payload is a pickle of the dictionary returned by `to_dict()`.

!!! warning "Trusted files only"

    Loading a checkpoint calls `pickle.loads` on the archive payload. Do not
    load checkpoints from untrusted sources.

## Scheduler state

The trainer carries `checkpoint.scheduler_state` into every checkpoint it
creates, but it does not update or apply that state. If you use a learning-rate
schedule, manage the schedule in your optimizer or in a wrapper around it.

## Custom extras and metadata

The trainer reads only `extras["metrics_history"]`. It does not preserve other
extras or metadata in the returned checkpoint. If you need durable custom
fields, add them after training:

```python
result.extras["run_name"] = "mlp-baseline"
result.metadata["notes"] = "trained with synthetic data"
result.save("./checkpoints")
```

## Checkpoint contents after training

The returned checkpoint contains:

- Final `params`
- Final `optimizer_state`
- `scheduler_state` copied from the input checkpoint
- `step`: total training steps
- `epoch`: `config.num_epochs`
- `extras["config"]`: `num_epochs` and `log_interval`
- `extras["metrics_history"]`: one record per epoch
- `metadata["timestamp"]`
- `metadata["training_completed"] = True`

Intermediate checkpoints also include `metadata["train_loss"]` and
`metadata["val_loss"]`.
