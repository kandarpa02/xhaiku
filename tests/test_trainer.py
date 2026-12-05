"""Tests for the single-loss, JIT-compiled trainer."""

from __future__ import annotations

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from xhaiku import transform
from xhaiku.training_tools import Accuracy, Checkpoint, TrainConfig, trainer


class MLP(hk.Module):
    def __call__(self, x):
        return hk.Linear(2)(x)


def make_loss(model, *, auxiliary=True):
    def loss_fn(params, batch, *, is_training=True):
        x, y = batch
        if is_training:
            logits = model.forward(x, params=params)
        else:
            logits = model.forward(x, params=params)
        loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, y))
        if auxiliary:
            return loss, {"predictions": logits}
        return loss

    return loss_fn


def make_setup(num_samples=8):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(num_samples, 4)).astype(np.float32)
    y = rng.integers(0, 2, size=num_samples, dtype=np.int32)
    train = [(x, y)]
    model = transform(jax.random.PRNGKey(0), input_shape=(1, 4))(MLP)
    optimizer = optax.adam(1e-2)
    checkpoint = Checkpoint(
        params=model.params,
        optimizer_state=optimizer.init(model.params),
    )
    return model, optimizer, checkpoint, train


def test_single_loss_train_step_updates_params_and_optimizer_state():
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_loss(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(num_epochs=2, log_interval=1),
    )

    assert result.epoch == 2
    assert result.step == 2
    assert len(result.extras["metrics_history"]) == 2
    assert not all(
        jnp.array_equal(before, after)
        for before, after in zip(
            jax.tree_util.tree_leaves(checkpoint.params),
            jax.tree_util.tree_leaves(result.params),
        )
    )


def test_compiled_train_step_matches_manual_optax_step():
    model, optimizer, checkpoint, train = make_setup()
    loss_fn = make_loss(model, auxiliary=False)

    def scalar_loss(params, batch):
        return loss_fn(params, batch, is_training=True)

    loss, gradients = jax.value_and_grad(scalar_loss)(
        checkpoint.params, train[0]
    )
    updates, expected_opt_state = optimizer.update(
        gradients, checkpoint.optimizer_state, checkpoint.params
    )
    expected_params = optax.apply_updates(checkpoint.params, updates)

    result = trainer(
        loss_fn,
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(num_epochs=1),
    )
    np.testing.assert_allclose(
        result.extras["metrics_history"][0]["train_loss"], float(loss)
    )
    for actual, expected in zip(
        jax.tree_util.tree_leaves(result.params),
        jax.tree_util.tree_leaves(expected_params),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    for actual, expected in zip(
        jax.tree_util.tree_leaves(result.optimizer_state),
        jax.tree_util.tree_leaves(expected_opt_state),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)



def test_static_training_mode_and_auxiliary_metrics():
    model, optimizer, checkpoint, train = make_setup()
    modes = []

    def loss_fn(params, batch, *, is_training=True):
        x, y = batch
        modes.append(is_training)
        logits = model.forward(x, params=params)
        loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, y))
        return loss, logits

    result = trainer(
        loss_fn,
        optimizer,
        [train, train],
        checkpoint,
        config=TrainConfig(num_epochs=1, log_interval=1),
        metrics=[Accuracy()],
    )
    assert modes == [True, False]
    assert "train_accuracy" in result.extras["metrics_history"][0]
    assert "val_accuracy" in result.extras["metrics_history"][0]


def test_haiku_training_branch_static_argnames_regression():
    """A Python training branch must be specialized, not traced as a boolean."""
    class TrainingAwareMLP(hk.Module):
        def __call__(self, x, *, is_training):
            if is_training:
                return hk.Linear(2, name="train_head")(x)
            return hk.Linear(2, name="eval_head")(x)

    # Merge parameter dictionaries from the two separately initialized branches.
    first = hk.transform(
        lambda x, is_training: TrainingAwareMLP()(x, is_training=is_training)
    ).init(jax.random.PRNGKey(1), jnp.ones((1, 4)), True)
    second = hk.transform(
        lambda x, is_training: TrainingAwareMLP()(x, is_training=is_training)
    ).init(jax.random.PRNGKey(1), jnp.ones((1, 4)), False)
    params = {**first, **second}
    optimizer = optax.adam(1e-3)
    x = jnp.ones((4, 4), dtype=jnp.float32)
    y = jnp.zeros((4,), dtype=jnp.int32)
    transformed = hk.transform(
        lambda x, is_training: TrainingAwareMLP()(x, is_training=is_training)
    )

    def loss_fn(params, batch, *, is_training=True):
        x, y = batch
        logits = transformed.apply(params, None, x, is_training)
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, y))

    result = trainer(
        loss_fn,
        optimizer,
        [[(x, y)], [(x, y)]],
        Checkpoint(params=params, optimizer_state=optimizer.init(params)),
        config=TrainConfig(num_epochs=1),
        static_argnames=("is_training",),
    )
    assert result.epoch == 1


def test_custom_static_kwargs():
    model, optimizer, checkpoint, train = make_setup()
    calls = []

    def loss_fn(params, batch, *, is_training=True, loss_scale=1.0, use_bias=True):
        x, y = batch
        if not use_bias:
            raise AssertionError("Static boolean should remain concrete")
        calls.append((is_training, loss_scale, use_bias))
        logits = model.forward(x, params=params)
        loss = loss_scale * jnp.mean(
            optax.softmax_cross_entropy_with_integer_labels(logits, y)
        )
        return loss

    trainer(
        loss_fn,
        optimizer,
        [train, train],
        checkpoint,
        config=TrainConfig(num_epochs=1),
        static_argnames=("is_training", "loss_scale", "use_bias"),
        static_kwargs={"loss_scale": 0.5, "use_bias": True},
    )
    assert calls == [(True, 0.5, True), (False, 0.5, True)]


def test_static_argnames_can_be_disabled():
    model, optimizer, checkpoint, train = make_setup()

    def loss_fn(params, batch):
        x, y = batch
        logits = model.forward(x, params=params)
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, y))

    result = trainer(
        loss_fn,
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(num_epochs=1),
        static_argnames=None,
    )
    assert result.epoch == 1


def test_metrics_use_auxiliary_predictions_without_model_apply():
    model, optimizer, checkpoint, train = make_setup()
    calls = []

    def loss_fn(params, batch):
        x, y = batch
        calls.append(1)
        logits = model.forward(x, params=params)
        loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, y))
        return loss, {"predictions": logits}

    trainer(
        loss_fn,
        optimizer,
        [train, train],
        checkpoint,
        config=TrainConfig(num_epochs=1),
        metrics=[Accuracy()],
        static_argnames=None,
    )
    assert len(calls) == 2


def test_metrics_require_predictions():
    model, optimizer, checkpoint, train = make_setup()
    with pytest.raises(ValueError, match="Metrics require loss_fn"):
        trainer(
            make_loss(model, auxiliary=False),
            optimizer,
            [train],
            checkpoint,
            config=TrainConfig(num_epochs=1),
            metrics=[Accuracy()],
        )


def test_checkpoint_save_and_load_resume(tmp_path):
    model, optimizer, checkpoint, train = make_setup()
    result = trainer(
        make_loss(model),
        optimizer,
        [train],
        checkpoint,
        config=TrainConfig(
            num_epochs=1,
            checkpoint_dir=str(tmp_path),
        ),
    )
    restored = Checkpoint.load(tmp_path / "epoch_0001.zip")
    assert restored.epoch == 1
    assert restored.step == 1
    assert restored.optimizer_state is not None

    resumed = trainer(
        make_loss(model),
        optimizer,
        [train],
        restored,
        config=TrainConfig(num_epochs=2),
    )
    assert resumed.epoch == 2
    assert resumed.step == 2


def test_checkpoint_resume_and_optimizer_state():
    model, optimizer, checkpoint, train = make_setup()
    config = TrainConfig(num_epochs=1, log_interval=1)
    first = trainer(
        make_loss(model), optimizer, [train], checkpoint, config=config
    )
    resumed = trainer(
        make_loss(model),
        optimizer,
        [train],
        first,
        config=TrainConfig(num_epochs=3, log_interval=1),
    )
    assert resumed.step == 3
    assert resumed.epoch == 3
    assert len(resumed.extras["metrics_history"]) == 3


def test_scalar_and_named_loss_output():
    model, optimizer, checkpoint, train = make_setup()

    def named_loss(params, batch):
        x, y = batch
        logits = model.forward(x, params=params)
        return {
            "loss": jnp.mean(
                optax.softmax_cross_entropy_with_integer_labels(logits, y)
            ),
            "predictions": logits,
        }

    result = trainer(
        named_loss,
        optimizer,
        [train, train],
        checkpoint,
        config=TrainConfig(num_epochs=1),
        metrics=[Accuracy()],
        static_argnames=(),
    )
    assert result.extras["metrics_history"][0]["val_accuracy"] >= 0


def test_trainer_validation_errors():
    model, optimizer, checkpoint, train = make_setup()
    loss = make_loss(model)
    with pytest.raises(ValueError, match="At least one"):
        trainer(loss, optimizer, [], checkpoint)
    with pytest.raises(ValueError, match="checkpoint"):
        trainer(loss, optimizer, [train], None)
    with pytest.raises(ValueError, match="positive"):
        trainer(loss, optimizer, [train], checkpoint, TrainConfig(log_interval=0))
    with pytest.raises(ValueError, match="must contain at least one batch"):
        trainer(loss, optimizer, [[]], checkpoint)
    with pytest.raises(ValueError, match="does not accept static arguments"):
        trainer(
            lambda params, batch: jnp.array(0.0),
            optimizer,
            [train],
            checkpoint,
        )
    with pytest.raises(ValueError, match="absent from static_argnames"):
        trainer(
            loss,
            optimizer,
            [train],
            checkpoint,
            static_kwargs={"unknown": 1},
        )
    with pytest.raises(ValueError, match="cannot be overridden"):
        trainer(
            loss,
            optimizer,
            [train],
            checkpoint,
            static_kwargs={"is_training": True},
        )
    with pytest.raises(ValueError, match="remain traced"):
        trainer(
            loss,
            optimizer,
            [train],
            checkpoint,
            static_argnames=("params",),
        )
