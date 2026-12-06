"""Checkpoint filename and save-strategy tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
import pytest

from test_trainer import make_setup, make_train
from xhaiku.training_tools import Checkpoint, TrainConfig, trainer


def test_checkpoint_save_prefixes(tmp_path):
    checkpoint = Checkpoint(params={"x": jnp.array(1.0)}, step=1000, epoch=3)
    epoch_path = checkpoint.save(tmp_path, prefix="epoch")
    step_path = checkpoint.save(tmp_path, prefix="step")

    assert epoch_path.name == "epoch_0003.zip"
    assert step_path.name == "step_00001000.zip"
    restored = Checkpoint.load(step_path)
    assert restored.step == 1000
    assert restored.epoch == 3
    with pytest.raises(ValueError, match="prefix"):
        checkpoint.save(tmp_path, prefix="unknown")


def test_default_strategy_saves_each_epoch(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_train(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(num_epochs=2, checkpoint_dir=str(tmp_path)),
    )
    assert result.epoch == 2
    assert sorted(path.name for path in tmp_path.glob("*.zip")) == [
        "step_00000001.zip",
        "step_00000002.zip",
    ]


def test_step_strategy_saves_at_global_steps(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_train(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(
            num_epochs=5,
            checkpoint_dir=str(tmp_path),
            save_strategy={"step": 2},
        ),
    )
    assert result.step == 5
    assert sorted(path.name for path in tmp_path.glob("*.zip")) == [
        "step_00000002.zip",
        "step_00000004.zip",
    ]


def test_combined_strategy_saves_independently_and_deduplicates(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_train(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(
            num_epochs=4,
            checkpoint_dir=str(tmp_path),
            save_strategy={"step": 2, "epoch": 1},
        ),
    )
    assert result.step == 4
    # Steps 2 and 4 trigger both schedules, but must be written only once.
    assert sorted(path.name for path in tmp_path.glob("*.zip")) == [
        "step_00000001.zip",
        "step_00000002.zip",
        "step_00000003.zip",
        "step_00000004.zip",
    ]


def test_combined_strategy_epoch_without_step_trigger(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_train(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(
            num_epochs=3,
            checkpoint_dir=str(tmp_path),
            save_strategy={"step": 2, "epoch": 3},
        ),
    )
    assert result.step == 3
    assert sorted(path.name for path in tmp_path.glob("*.zip")) == [
        "step_00000002.zip",
        "step_00000003.zip",
    ]


def test_coincident_epoch_save_has_validation_metadata(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_train(model),
        optimizer,
        [train, train],
        checkpoint,
        config=TrainConfig(
            num_epochs=1,
            checkpoint_dir=str(tmp_path),
            save_strategy={"step": 1, "epoch": 1},
        ),
    )
    assert result.step == 1
    files = list(tmp_path.glob("*.zip"))
    assert len(files) == 1
    restored = Checkpoint.load(files[0])
    assert restored.epoch == 1
    assert restored.extras["config"]["save_strategy"] == {"step": 1, "epoch": 1}
    assert restored.metadata["val_loss"] is not None


def test_empty_strategy_disables_saves(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_train(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(
            num_epochs=2,
            checkpoint_dir=str(tmp_path),
            save_strategy={},
        ),
    )
    assert result.step == 2
    assert list(tmp_path.glob("*.zip")) == []


def test_no_checkpoint_dir_disables_saves(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_train(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(
            num_epochs=1,
            save_strategy={"step": 1, "epoch": 1},
        ),
    )
    assert result.step == 1
    assert list(tmp_path.glob("*.zip")) == []


def test_resume_continues_step_schedule(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    first = trainer(
        make_train(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(
            num_epochs=2,
            checkpoint_dir=str(tmp_path),
            save_strategy={"step": 2},
        ),
    )
    restored = Checkpoint.load(tmp_path / "step_00000002.zip")
    assert restored.step == 2
    second = trainer(
        make_train(model),
        optimizer,
        [train],
        restored,
        config=TrainConfig(
            num_epochs=3,
            checkpoint_dir=str(tmp_path),
            save_strategy={"step": 2},
        ),
    )
    assert second.step == 4
    assert (tmp_path / "step_00000004.zip").exists()


def test_strategy_stored_in_checkpoint_config(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    strategy = {"step": 2, "epoch": 1}
    trainer(
        make_train(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(
            num_epochs=1,
            checkpoint_dir=str(tmp_path),
            save_strategy=strategy,
        ),
    )
    restored = Checkpoint.load(tmp_path / "step_00000001.zip")
    assert restored.extras["config"]["save_strategy"] == strategy


def test_save_strategy_validation():
    model, optimizer, checkpoint, train = make_setup()
    fn = make_train(model)
    invalid = [
        {"unknown": 1},
        {"step": 0},
        {"epoch": -1},
        {"step": True},
        {"step": 1.5},
    ]
    for strategy in invalid:
        with pytest.raises(ValueError):
            trainer(
                fn,
                optimizer,
                [train],
                checkpoint,
                config=TrainConfig(save_strategy=strategy),
            )
    with pytest.raises(TypeError, match="mapping"):
        trainer(
            fn,
            optimizer,
            [train],
            checkpoint,
            config=TrainConfig(save_strategy=1),
        )
