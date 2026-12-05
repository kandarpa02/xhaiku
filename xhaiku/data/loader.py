"""Re-iterable NumPy data loading with a Grain execution backend."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
import inspect
from pathlib import Path
import sys
from typing import Any, Generic, TypeAlias, TypeVar

import grain
import jax
import jax.numpy as jnp
import numpy as np


Batch: TypeAlias = tuple[Any, Any]
PathLike: TypeAlias = str | Path
NumpySource: TypeAlias = (
    tuple[Any, Any]
    | tuple[PathLike, PathLike]
    | PathLike
    | Sequence[Batch]
)
T = TypeVar("T")
U = TypeVar("U")


def _validate_path(path: PathLike, extension: str) -> Path:
    path = Path(path)
    if path.suffix.lower() != extension:
        raise ValueError(f"Expected a {extension} file, got {path!s}.")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_npy(path: PathLike, mmap: bool) -> np.ndarray:
    path = _validate_path(path, ".npy")
    return np.load(
        path,
        mmap_mode="r" if mmap else None,
        allow_pickle=False,
    )


def _load_npz(
    path: PathLike,
    keys: tuple[str, str],
    mmap: bool,
) -> tuple[np.ndarray, np.ndarray]:
    path = _validate_path(path, ".npz")
    if mmap:
        raise ValueError(
            "Memory mapping is supported only for .npy files, not .npz archives."
        )

    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in keys if key not in archive.files]
        if missing:
            raise KeyError(
                f"Missing NPZ keys {missing!r} in {path!s}. "
                f"Available keys: {archive.files!r}."
            )
        return _validate_arrays(*(np.asarray(archive[key]) for key in keys))


def _validate_arrays(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim == 0 or y.ndim == 0:
        raise ValueError("x and y must have a leading sample dimension.")
    if len(x) == 0:
        raise ValueError("The dataset must contain at least one sample.")
    if len(x) != len(y):
        raise ValueError(
            f"x and y must have the same first dimension; got {len(x)} and {len(y)}."
        )
    return x, y


def _identity(batch: Batch) -> Batch:
    return batch


def _non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")


def _samples_length(samples: Sequence[Any]) -> int:
    if not samples:
        raise ValueError("The dataset must contain at least one sample.")
    if not isinstance(samples[0], (tuple, list)) or len(samples[0]) != 2:
        raise TypeError("Each sample must be a two-element (x, y) tuple/list.")
    return len(samples)


def _looks_like_sample(value: Any) -> bool:
    """Distinguish an (x, y) sample from one side of an array-like pair."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return False
    x, y = value
    if np.asarray(x).ndim == 0 or np.asarray(y).ndim == 0:
        return True
    if isinstance(x, (list, np.ndarray)) and isinstance(y, (list, np.ndarray)):
        # The usual two-sample representation: each sample's x and y have the
        # same length, and the two samples have matching structures.
        try:
            return (
                len(x) == len(y)
                and len(value[0][0]) == len(value[1][0])
                and len(value[0][1]) == len(value[1][1])
            )
        except (TypeError, ValueError):
            return False
    return False


@dataclass(frozen=True)
class _Config:
    batch_size: int = 32
    shuffle: bool = False
    seed: int | None = None
    drop_remainder: bool = False
    num_threads: int = 0
    prefetch_buffer_size: int = 2
    num_workers: int = 0
    per_worker_buffer_size: int = 1
    to_jax: bool = False
    device: Any = None


class _ArrayPairSource:
    """Lazy random access to aligned arrays without copying the dataset."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self._x = x
        self._y = y

    def __len__(self) -> int:
        return len(self._x)

    def __getitem__(self, index: int) -> Batch:
        return self._x[index], self._y[index]

    def __repr__(self) -> str:
        return f"ArrayPairSource(num_samples={len(self)})"


class NumpyDataLoader(Generic[T]):
    """A re-iterable, Grain-backed loader that yields ``(x, y)`` batches.

    ``source`` can be a pair of NumPy arrays, a pair of ``.npy`` paths, one
    ``.npz`` path, or an iterable of ``(x, y)`` samples. Each ``__iter__`` call
    creates an independent iterator for one epoch.
    """

    def __init__(
        self,
        source: NumpySource,
        *,
        batch_size: int = 32,
        shuffle: bool = False,
        seed: int | None = None,
        drop_remainder: bool = False,
        keys: tuple[str, str] = ("x", "y"),
        mmap: bool = False,
        dtype: Any | tuple[Any, Any] | None = None,
        map_fn: Callable[[Batch], T] | None = None,
        num_threads: int = 0,
        prefetch_buffer_size: int = 2,
        num_workers: int = 0,
        per_worker_buffer_size: int = 1,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        for name, value in (
            ("num_threads", num_threads),
            ("prefetch_buffer_size", prefetch_buffer_size),
            ("num_workers", num_workers),
            ("per_worker_buffer_size", per_worker_buffer_size),
        ):
            _non_negative_int(name, value)
        if num_workers and (num_threads or prefetch_buffer_size):
            raise ValueError(
                "Thread prefetching and worker processes are configured separately. "
                "Set num_threads=0 and prefetch_buffer_size=0 when num_workers > 0."
            )
        if num_workers and sys.platform == "win32":
            raise NotImplementedError(
                "Grain multiprocess prefetch is not supported by NumpyDataLoader "
                "on Windows because its shared-memory transport is unreliable "
                "there. Use num_threads for host-side prefetching instead."
            )
        if num_workers and per_worker_buffer_size == 0:
            raise ValueError("per_worker_buffer_size must be positive with workers.")
        if not isinstance(shuffle, bool) or not isinstance(drop_remainder, bool):
            raise TypeError("shuffle and drop_remainder must be booleans.")
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not 0 <= seed < 2**32
        ):
            raise ValueError("seed must be an integer between 0 and 2**32 - 1.")
        if len(keys) != 2 or not all(isinstance(key, str) and key for key in keys):
            raise ValueError("keys must contain exactly two nonempty strings.")
        if isinstance(source, (str, Path, tuple)):
            pass
        elif isinstance(source, list) and len(source) == 2 and all(
            isinstance(item, (np.ndarray, str, Path)) for item in source
        ):
            source = tuple(source)
        else:
            try:
                source = tuple(source)  # Materialize one-shot sample iterators once.
            except TypeError as error:
                raise TypeError(
                    "source must be an array pair, .npy path pair, .npz path, "
                    "or iterable of (x, y) samples."
                ) from error

        self._source = source
        self._keys = keys
        self._mmap = mmap
        self._dtype = dtype
        self._map_fn = map_fn or _identity
        self._jax_transforms: tuple[
            tuple[Callable[..., T], Any | None], ...
        ] = ()
        self._config = _Config(
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            drop_remainder=drop_remainder,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
            num_workers=num_workers,
            per_worker_buffer_size=per_worker_buffer_size,
        )
        if self._config.shuffle and self._config.seed is None:
            raise ValueError("seed is required when shuffle=True.")
        self._arrays = self._resolve_source()
        self._num_samples = (
            len(self._arrays[0])
            if self._arrays is not None
            else _samples_length(self._source)
        )

    @classmethod
    def from_arrays(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        **kwargs: Any,
    ) -> NumpyDataLoader:
        """Create a loader from an aligned pair of arrays."""
        return cls((x, y), **kwargs)

    @classmethod
    def from_npy(
        cls,
        x_path: PathLike,
        y_path: PathLike,
        **kwargs: Any,
    ) -> NumpyDataLoader:
        """Create a loader from a pair of ``.npy`` files."""
        return cls((x_path, y_path), **kwargs)

    @classmethod
    def from_npz(
        cls,
        path: PathLike,
        *,
        keys: tuple[str, str] = ("x", "y"),
        **kwargs: Any,
    ) -> NumpyDataLoader:
        """Create a loader from an ``.npz`` archive."""
        return cls(path, keys=keys, **kwargs)

    def _resolve_source(self) -> tuple[np.ndarray, np.ndarray] | None:
        source = self._source
        if isinstance(source, (str, Path)):
            return _load_npz(source, self._keys, self._mmap)
        if isinstance(source, (tuple, list)) and len(source) == 2:
            if _looks_like_sample(source[0]) and _looks_like_sample(source[1]):
                return None
            if all(isinstance(item, (str, Path)) for item in source):
                return (
                    _load_npy(source[0], self._mmap),
                    _load_npy(source[1], self._mmap),
                )
            if any(isinstance(item, (str, Path)) for item in source):
                raise TypeError("Both paths in an (x_path, y_path) pair are required.")
            if all(isinstance(item, (np.ndarray, jax.Array)) for item in source):
                return _validate_arrays(*source)
            if all(isinstance(item, list) for item in source):
                try:
                    return _validate_arrays(*source)
                except ValueError:
                    pass
            raise TypeError(
                "A two-element source must be an array pair or .npy path pair. "
                "Wrap a list of two samples in an outer tuple if necessary."
            )
        return None

    def _prepare_sample(self, sample: Batch) -> Batch:
        if not isinstance(sample, (tuple, list)) or len(sample) != 2:
            raise TypeError("Each sample must be a two-element (x, y) tuple/list.")
        x, y = np.asarray(sample[0]), np.asarray(sample[1])
        if self._dtype is not None:
            if isinstance(self._dtype, tuple) and len(self._dtype) == 2:
                x_dtype, y_dtype = self._dtype
            elif isinstance(self._dtype, tuple):
                raise ValueError("dtype must be one dtype or a pair of dtypes.")
            else:
                x_dtype, y_dtype = self._dtype, None
            if x_dtype is not None:
                x = x.astype(x_dtype, copy=False)
            if y_dtype is not None:
                y = y.astype(y_dtype, copy=False)
        return x, y

    def _source_for_grain(self) -> Any:
        if self._arrays is not None:
            x, y = self._arrays
            return _ArrayPairSource(x, y)
        return self._source

    def _map_pipeline(self) -> grain.MapDataset[T]:
        dataset = grain.MapDataset.source(self._source_for_grain()).map(
            self._prepare_sample
        )
        if self._map_fn is not _identity:
            dataset = dataset.map(self._map_fn)
        if self._config.shuffle:
            if self._config.seed is None:
                raise ValueError("seed is required when shuffle=True.")
            dataset = dataset.seed(self._config.seed).shuffle()
        return dataset

    def __len__(self) -> int:
        """Return the number of batches in one epoch."""
        if self._config.drop_remainder:
            return self._num_samples // self._config.batch_size
        return (self._num_samples + self._config.batch_size - 1) // self._config.batch_size

    def __iter__(self) -> Iterator[T]:
        """Iterate one epoch with an independent iterator."""
        return self._iter_epochs(0, 1)

    def epochs(self, num_epochs: int) -> Sequence[T]:
        """Return a re-iterable sequence of multiple epochs.

        Each epoch gets a different deterministic shuffle order. Iterating the
        returned object again reproduces the same sequence of epochs.
        """
        if isinstance(num_epochs, bool) or not isinstance(num_epochs, int) or num_epochs <= 0:
            raise ValueError("num_epochs must be a positive integer.")
        return _EpochSequence(self, num_epochs)

    def _iter_epochs(self, start_epoch: int, count: int) -> Iterator[T]:
        dataset = self._map_pipeline().batch(
            self._config.batch_size,
            drop_remainder=self._config.drop_remainder,
        )
        if start_epoch or count > 1:
            # Grain folds the epoch into its shuffle seed when a dataset is
            # repeated. Concatenating one complete epoch at a time preserves
            # epoch boundaries, including partial final batches.
            dataset = dataset.repeat(start_epoch + count)
        dataset = dataset.to_iter_dataset(
            grain.ReadOptions(
                num_threads=self._config.num_threads,
                prefetch_buffer_size=self._config.prefetch_buffer_size,
            )
        )
        if self._config.num_workers:
            dataset = dataset.mp_prefetch(
                grain.MultiprocessingOptions(
                    num_workers=self._config.num_workers,
                    per_worker_buffer_size=self._config.per_worker_buffer_size,
                )
            )
        iterator = iter(dataset)
        try:
            for _ in range(start_epoch * len(self)):
                next(iterator)
            batches = len(self) * count
            for index in range(batches):
                epoch = start_epoch + index // len(self)
                step = index % len(self)
                batch = next(iterator)
                for transform, base_key in self._jax_transforms:
                    if base_key is not None:
                        key = jax.random.fold_in(base_key, epoch)
                        key = jax.random.fold_in(key, step)
                        batch = transform(batch, key)
                    else:
                        batch = transform(batch)
                if self._config.to_jax:
                    batch = jax.tree_util.tree_map(
                        lambda value: jax.device_put(
                            jnp.asarray(value), device=self._config.device
                        ),
                        batch,
                    )
                yield batch
        finally:
            if hasattr(iterator, "close"):
                iterator.close()

    def map(self, transform: Callable[[T], U]) -> NumpyDataLoader[U]:
        """Apply a host-side transform to every sample before batching."""
        clone = self._clone()
        previous = clone._map_fn
        clone._map_fn = lambda sample: transform(previous(sample))
        return clone

    def jax_map(
        self,
        transform: Callable[..., T],
        *,
        key: Any | None = None,
        jit: bool = True,
    ) -> NumpyDataLoader[T]:
        """Apply a pure JAX transform to every batch.

        When ``key`` is provided, ``transform(batch, key)`` is called with a key
        derived from the base key, epoch, and batch index. File I/O and iterator
        operations cannot be JIT compiled; only these numerical batch functions
        are eligible for ``jit``.
        """
        if inspect.isgeneratorfunction(transform):
            raise TypeError(
                "jax_map transforms must return batches, not Python generators."
            )
        clone = self._clone()
        compiled = jax.jit(transform) if jit else transform
        clone._jax_transforms += ((compiled, key),)
        return clone

    def to_jax(self, *, device: Any = None) -> NumpyDataLoader[T]:
        """Return a loader that transfers each output leaf to a JAX device."""
        clone = self._clone()
        clone._config = replace(self._config, to_jax=True, device=device)
        return clone

    def _clone(self) -> NumpyDataLoader[T]:
        clone = object.__new__(NumpyDataLoader)
        clone.__dict__.update(self.__dict__)
        return clone


class _EpochSequence(Generic[T], Sequence[T]):
    def __init__(self, loader: NumpyDataLoader[T], num_epochs: int) -> None:
        self._loader = loader
        self._num_epochs = num_epochs

    def __len__(self) -> int:
        return len(self._loader) * self._num_epochs

    def __iter__(self) -> Iterator[T]:
        return self._loader._iter_epochs(0, self._num_epochs)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return list(self)[index]
        length = len(self)
        if index < 0:
            index += length
        if not 0 <= index < length:
            raise IndexError(index)
        batches_per_epoch = len(self._loader)
        epoch, step = divmod(index, batches_per_epoch)
        for position, batch in enumerate(self._loader._iter_epochs(epoch, 1)):
            if position == step:
                return batch
        raise IndexError(index)


__all__ = ["NumpyDataLoader"]
