---
title: Checkpoint management
description: Save, load, update, and inspect xhaiku checkpoints.
---

# Checkpoint management

`Checkpoint` stores parameters, optimizer state, progress, and arbitrary
application data. Optax's optimizer state includes any learning-rate schedule
counters, so they are saved and restored automatically.

## Create a checkpoint

```python
from xhaiku.training_tools import Checkpoint

checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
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

By default, the filename uses the checkpoint's epoch:

```text
epoch_0000.zip
epoch_0001.zip
step_00000002.zip
```

Saving the same epoch again overwrites the existing archive.

For a global-step filename, use `prefix="step"`:

```python
path = checkpoint.save("./checkpoints", prefix="step")
# step_00001000.zip when checkpoint.step == 1000
```

The trainer uses step-based filenames for scheduled saves so multiple
checkpoints within one epoch do not overwrite each other.

## Scheduled trainer checkpoints

Configure saving with `TrainConfig.save_strategy`. The default is
`{"epoch": 1}`:

```python
from xhaiku.training_tools import TrainConfig

config = TrainConfig(
    num_epochs=100,
    checkpoint_dir="./checkpoints",
    save_strategy={"epoch": 1},
)
```

For long runs, save every 1000 **global training steps**:

```python
config = TrainConfig(
    num_epochs=100,
    checkpoint_dir="./checkpoints",
    save_strategy={"step": 1000},
)
```

Combine independent schedules to save every 1000 steps **and** at the end of
every epoch:

```python
config = TrainConfig(
    num_epochs=100,
    checkpoint_dir="./checkpoints",
    save_strategy={"step": 1000, "epoch": 1},
)
```

The step trigger uses `checkpoint.step`, not the step within the current epoch.
For example, it saves after global steps 1000, 2000, 3000, and so on. A
mid-epoch step save contains the latest training loss and `val_loss=None`.
Epoch saves happen after training and validation and include the current
validation loss. If both conditions coincide at the same global step, only one
final archive remains, with the epoch-boundary metadata.

Use `save_strategy={}` to disable scheduled saves. `checkpoint_dir=None` also
disables disk writes regardless of strategy. Scheduled trainer checkpoints use
`step_XXXXXXXX.zip` filenames to avoid collisions.

!!! note "Mid-epoch resume behavior"

    A step-triggered save stores the current epoch index and global step. When
    it is loaded, the trainer resumes that epoch from its beginning; it does
    not skip batches already completed within that epoch. Epoch-boundary saves
    resume from the next epoch. Exact mid-epoch dataloader position is not
    currently checkpointed.

## Load

```python
from xhaiku.training_tools import Checkpoint

restored = Checkpoint.load("./checkpoints/step_00000002.zip")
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

This returns a shallow dictionary of the checkpoint fields. Pytrees such as
the optimizer state are kept as-is so their exact structure and types survive
pickling.

## Inspect the archive

A checkpoint is a ZIP file with a single `checkpoint.bin` entry:

```python
import zipfile

with zipfile.ZipFile("./checkpoints/step_00000002.zip") as archive:
    print(archive.namelist())
    payload = archive.read("checkpoint.bin")
```

The payload is a pickle of the dictionary returned by `to_dict()`.

!!! warning "Trusted files only"

    Loading a checkpoint calls `pickle.loads` on the archive payload. Do not
    load checkpoints from untrusted sources.

## Scheduler state

Learning-rate schedules are managed by Optax. The schedule counter is stored
inside `optimizer_state` (for example, `ScaleByScheduleState.count`), so no
separate scheduler field is needed. Save and load the checkpoint normally and
the schedule continues where it left off.

Older checkpoint archives that contain a `scheduler_state` entry still load;
the obsolete entry is ignored.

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
- Final `optimizer_state`, including any schedule counter
- `step`: total training steps
- `epoch`: `config.num_epochs`
- `extras["config"]`: `num_epochs`, `log_interval`, and `save_strategy`
- `extras["metrics_history"]`: one record per epoch
- `metadata["timestamp"]`
- `metadata["training_completed"] = True`

Intermediate checkpoints also include `metadata["train_loss"]` and
`metadata["val_loss"]`.
