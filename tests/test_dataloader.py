"""Tests for the Grain-backed NumPy data loader."""

from __future__ import annotations

import numpy as np
import pytest

from xhaiku.data import NumpyDataLoader


def labels(loader):
    return [batch[1].tolist() for batch in loader]


def test_array_pair_batches_and_reiterates():
    x = np.arange(40).reshape(10, 4)
    y = np.arange(10)
    loader = NumpyDataLoader.from_arrays(x, y, batch_size=3)

    assert len(loader) == 4
    batches = list(loader)
    assert batches[0][0].shape == (3, 4)
    assert batches[-1][0].shape == (1, 4)
    assert labels(loader) == labels(loader)
    assert isinstance(batches[0], tuple)
    assert batches[0][0].dtype == x.dtype


def test_list_samples_and_generator_sources():
    two_samples = [(np.array([index]), index) for index in range(2)]
    loader = NumpyDataLoader(two_samples, batch_size=2)
    assert labels(loader) == [[0, 1]]
    assert len(loader) == 1

    samples = [(np.array([index]), index) for index in range(6)]
    assert labels(NumpyDataLoader(samples, batch_size=2)) == [[0, 1], [2, 3], [4, 5]]
    assert labels(NumpyDataLoader((sample for sample in samples), batch_size=2)) == [
        [0, 1],
        [2, 3],
        [4, 5],
    ]


def test_array_like_pair():
    loader = NumpyDataLoader(
        ([[1, 2], [3, 4]], [0, 1]), batch_size=2
    )
    x, y = next(iter(loader))
    assert x.dtype == np.int64
    np.testing.assert_array_equal(x, np.array([[1, 2], [3, 4]]))
    np.testing.assert_array_equal(y, np.array([0, 1]))


def test_npy_pair_and_memory_mapping(tmp_path):
    x = np.arange(40).reshape(10, 4)
    y = np.arange(10)
    x_path = tmp_path / "x.npy"
    y_path = tmp_path / "y.npy"
    np.save(x_path, x)
    np.save(y_path, y)

    loader = NumpyDataLoader.from_npy(
        x_path, y_path, batch_size=4, mmap=True, shuffle=True, seed=0
    )

    assert isinstance(loader._arrays[0], np.memmap)
    assert len(loader) == 3
    assert sorted(np.concatenate([batch[1] for batch in loader]).tolist()) == list(range(10))
    assert labels(loader) == labels(loader)


def test_npz_custom_keys_and_validation(tmp_path):
    path = tmp_path / "train.npz"
    np.savez(path, images=np.arange(20).reshape(5, 4), labels=np.arange(5))
    loader = NumpyDataLoader.from_npz(
        path, keys=("images", "labels"), batch_size=2
    )
    assert labels(loader) == [[0, 1], [2, 3], [4]]

    with pytest.raises(KeyError, match="Available keys"):
        NumpyDataLoader.from_npz(path)
    with pytest.raises(ValueError, match="only for .npy"):
        NumpyDataLoader.from_npz(path, keys=("images", "labels"), mmap=True)


def test_mismatched_empty_and_invalid_sources(tmp_path):
    with pytest.raises(ValueError, match="same first dimension"):
        NumpyDataLoader((np.zeros((3, 2)), np.zeros(4)))
    with pytest.raises(ValueError, match="at least one sample"):
        NumpyDataLoader((np.zeros((0, 2)), np.zeros(0)))
    with pytest.raises(TypeError, match="array pair"):
        NumpyDataLoader((np.zeros((3, 2)), [0, 1, 2]))
    with pytest.raises(ValueError, match="at least one sample"):
        NumpyDataLoader([])
    with pytest.raises(TypeError, match="two-element"):
        NumpyDataLoader([(1, 2, 3)])
    with pytest.raises(FileNotFoundError):
        NumpyDataLoader.from_npy(tmp_path / "missing.npy", tmp_path / "y.npy")


def test_deterministic_epochs_reshuffle_and_preserve_samples():
    loader = NumpyDataLoader(
        (np.arange(40).reshape(10, 4), np.arange(10)),
        batch_size=3,
        shuffle=True,
        seed=42,
    )
    epochs = loader.epochs(3)
    first = labels(loader)
    sequence = list(epochs)

    assert len(epochs) == 12
    assert [batch[1].tolist() for batch in sequence[:4]] == first
    assert [batch[1].tolist() for batch in sequence[4:8]] != first
    assert [batch[1].tolist() for batch in sequence] == [
        batch[1].tolist() for batch in epochs
    ]
    assert epochs[4][1].tolist() == sequence[4][1].tolist()
    assert epochs[-1][1].tolist() == sequence[-1][1].tolist()
    for epoch in range(3):
        assert sorted(
            np.concatenate([batch[1] for batch in sequence[epoch * 4 : (epoch + 1) * 4]]).tolist()
        ) == list(range(10))


def test_independent_iterators():
    loader = NumpyDataLoader(
        (np.arange(40).reshape(10, 4), np.arange(10)),
        batch_size=3,
        shuffle=True,
        seed=42,
    )
    left, right = iter(loader), iter(loader)
    assert next(left)[1].tolist() == next(right)[1].tolist()
    assert next(left)[1].tolist() == next(right)[1].tolist()
    left.close()
    right.close()


def test_drop_remainder_and_empty_epoch():
    arrays = (np.arange(10), np.arange(10))
    assert len(NumpyDataLoader(arrays, batch_size=3)) == 4
    assert len(NumpyDataLoader(arrays, batch_size=3, drop_remainder=True)) == 3
    empty = NumpyDataLoader(arrays, batch_size=20, drop_remainder=True)
    assert len(empty) == 0
    assert list(empty) == []
    assert list(empty.epochs(2)) == []


def test_host_map_dtype_and_jax_batch_transform():
    import jax
    import jax.numpy as jnp

    loader = NumpyDataLoader(
        (np.arange(12, dtype=np.int32).reshape(6, 2), np.arange(6)),
        batch_size=3,
        dtype=(np.float32, np.int32),
    ).map(lambda sample: (sample[0] + 1, sample[1]))
    loader = loader.jax_map(lambda batch: (batch[0] * 2, batch[1])).to_jax()

    x, y = next(iter(loader))
    assert isinstance(x, jax.Array)
    assert x.dtype == jnp.float32
    np.testing.assert_array_equal(x, np.array([[2, 4], [6, 8], [10, 12]]))
    assert y.dtype == jnp.int32


def test_keyed_jax_transform_reproducible_across_epochs():
    import jax

    def add_noise(batch, key):
        x, y = batch
        return x + jax.random.normal(key, x.shape), y

    arrays = (np.zeros((6, 2), dtype=np.float32), np.arange(6))
    base = NumpyDataLoader(arrays, batch_size=3)
    loader = base.jax_map(add_noise, key=jax.random.PRNGKey(42), jit=True)
    epochs = loader.epochs(2)
    first, second = list(epochs), list(epochs)
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left[0], right[0])
    assert not np.array_equal(first[0][0], first[1][0])
    assert base._jax_transforms == ()

    def python_generator(batch):
        yield batch

    with pytest.raises(TypeError, match="not Python generators"):
        base.jax_map(python_generator)


def test_jax_map_without_jit():
    loader = NumpyDataLoader(
        (np.ones((2, 2)), np.arange(2)), batch_size=2
    ).jax_map(lambda batch: batch, jit=False)
    assert next(iter(loader))[0].shape == (2, 2)


def test_thread_prefetching():
    loader = NumpyDataLoader(
        (np.arange(100).reshape(50, 2), np.arange(50)),
        batch_size=5,
        num_threads=2,
        prefetch_buffer_size=4,
    )
    assert len(list(loader)) == 10


def test_windows_worker_processes_fail_clearly(monkeypatch):
    monkeypatch.setattr("xhaiku.data.loader.sys.platform", "win32")
    with pytest.raises(NotImplementedError, match="Use num_threads"):
        NumpyDataLoader(
            (np.ones((2, 2)), np.ones(2)),
            num_workers=1,
            prefetch_buffer_size=0,
        )


def test_shuffle_requires_seed_and_options_are_validated():
    arrays = (np.ones((2, 2)), np.ones(2))
    with pytest.raises(ValueError, match="seed is required"):
        list(NumpyDataLoader(arrays, shuffle=True))
    for kwargs in (
        {"batch_size": 0},
        {"batch_size": True},
        {"num_threads": -1},
        {"prefetch_buffer_size": -1},
        {"num_workers": -1},
        {"seed": -1},
    ):
        with pytest.raises(ValueError):
            NumpyDataLoader(arrays, **kwargs)
    with pytest.raises(ValueError, match="configured separately"):
        NumpyDataLoader(arrays, num_workers=1)
    with pytest.raises(ValueError, match="positive integer"):
        NumpyDataLoader(arrays).epochs(0)


@pytest.mark.skipif(
    __import__("sys").platform == "win32",
    reason="Grain multiprocess shared-memory transport is unsupported on Windows.",
)
def test_worker_processes(tmp_path):
    # A real script is required because multiprocessing may use spawn.
    script = tmp_path / "worker_test.py"
    script.write_text(
        """
import numpy as np
from xhaiku.data import NumpyDataLoader

if __name__ == "__main__":
    loader = NumpyDataLoader(
        (np.arange(24).reshape(12, 2), np.arange(12)),
        batch_size=3,
        num_workers=1,
        prefetch_buffer_size=0,
    )
    batches = list(loader)
    assert len(batches) == 4
    assert batches[0][0].shape == (3, 2)
    print("worker-loader-ok")
""",
        encoding="utf-8",
    )
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert "worker-loader-ok" in result.stdout


def test_loader_with_trainer():
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import optax

    from xhaiku import transform
    from xhaiku.training_tools import Accuracy, Checkpoint, TrainConfig, trainer

    class MLP(hk.Module):
        def __call__(self, x):
            return hk.Linear(2)(x)

    def train_fn(params, batch, *, is_training=True):
        x, y = batch
        logits = model.forward(x, params=params)
        loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, y))
        return loss, {"predictions": logits}

    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 4)).astype(np.float32)
    y = rng.integers(0, 2, size=8, dtype=np.int32)
    train = NumpyDataLoader((x, y), batch_size=4, shuffle=True, seed=42).to_jax()
    val = NumpyDataLoader((x, y), batch_size=4).to_jax()
    model = transform(jax.random.PRNGKey(0), input_shape=(1, 4))(MLP)
    optimizer = optax.adam(1e-3)

    result = trainer(
        train_fn,
        optimizer,
        [train, val],
        checkpoint=Checkpoint(
            params=model.params,
            optimizer_state=optimizer.init(model.params),
        ),
        config=TrainConfig(num_epochs=2, log_interval=1),
        metrics=[Accuracy()],
    )

    assert result.epoch == 2
    assert result.step == 4
    assert len(result.extras["metrics_history"]) == 2
