# -*- coding: utf-8 -*-
"""Unified fake JAX doubles for single-host and multi-host TPU worker unit tests."""
from __future__ import annotations

import contextlib
import sys
import types
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@contextlib.contextmanager
def patch_sys_modules(mapping: Mapping[str, Any]):
    saved = {k: sys.modules[k] if k in sys.modules else None for k in mapping}
    try:
        for k, v in mapping.items():
            sys.modules[k] = v
        yield
    finally:
        for k, orig in saved.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


class FakeQ38Array:
    """Minimal single-host fake JAX array for weight-loading unit tests."""

    def __init__(self, host: np.ndarray, device: Any = None) -> None:
        self.host = host
        self.shape = tuple(host.shape)
        self.dtype = host.dtype
        self.device = device

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return self.host if dtype is None else self.host.astype(dtype)

    def __getitem__(self, index: Any) -> Any:
        return self.host[index]

    def reshape(self, *shape: Any) -> FakeQ38Array:
        return FakeQ38Array(self.host.reshape(shape if len(shape) > 1 else shape[0]), self.device)

    def _set_idx(self, idx: Any, val: Any) -> FakeQ38Array:
        h = self.host.copy()
        h[idx] = val
        return FakeQ38Array(h, self.device)

    @property
    def at(self) -> Any:
        owner = self

        class _At:
            def __getitem__(self, idx: Any) -> Any:
                return types.SimpleNamespace(set=lambda v: owner._set_idx(idx, v))

        return _At()


class FakeDevice:
    def __init__(self, index: int = 0) -> None:
        self.index = index
        self.id = index
        self.device_kind = "FAKE_CPU"


class FakeJax:
    def __init__(self, num_devices: int = 1) -> None:
        self.devices_list = [FakeDevice(i) for i in range(num_devices)]
        self.put_calls: List[Tuple[Tuple[int, ...], Any]] = []

    def devices(self) -> List[FakeDevice]:
        return list(self.devices_list)

    def zeros(self, shape: Sequence[int], dtype: Any = None) -> FakeQ38Array:
        del dtype
        return FakeQ38Array(np.zeros(tuple(int(d) for d in shape), np.float32))

    def asarray(self, x: Any) -> Any:
        return x if type(x) is FakeQ38Array else np.asarray(x)

    def bitcast_convert_type(self, arr: Any, _dt: Any) -> Any:
        return arr if type(arr) is FakeQ38Array else np.asarray(arr)

    def concatenate(self, parts: Sequence[Any], axis: int = 0) -> FakeQ38Array:
        hosts = [p.host if type(p) is FakeQ38Array else np.asarray(p) for p in parts]
        dev = next((p.device for p in parts if type(p) is FakeQ38Array and p.device is not None), None)
        return FakeQ38Array(np.concatenate(hosts, axis=axis), dev)

    def device_put(self, arr: Any, device: Any) -> FakeQ38Array:
        host = arr.host if type(arr) is FakeQ38Array else np.asarray(arr)
        self.put_calls.append((tuple(host.shape), device))
        return FakeQ38Array(np.ascontiguousarray(host), device)

    def jit(self, fn: Any, **kw: Any) -> Any:
        dev = kw["device"] if "device" in kw else None

        def _wrap(*a: Any, **k: Any) -> Any:
            out = fn(*a, **k)
            if type(out) is FakeQ38Array and dev is not None:
                out.device = dev
            return out

        return _wrap


def install_fake_jax(monkeypatch: Any, num_devices: int = 1) -> FakeJax:
    fake = FakeJax(num_devices)
    m_jax = types.ModuleType("jax")
    m_jnp = types.ModuleType("jax.numpy")
    m_lax = types.ModuleType("jax.lax")
    m_jax.devices = fake.devices
    m_jax.device_put = fake.device_put
    m_jax.jit = fake.jit
    m_jax.numpy = m_jnp
    m_jax.lax = m_lax
    m_jnp.zeros = fake.zeros
    m_jnp.asarray = fake.asarray
    m_jnp.concatenate = fake.concatenate
    m_jnp.float32 = "float32"
    m_jnp.bfloat16 = "bfloat16"
    m_jnp.float8_e4m3fn = "float8_e4m3fn"
    m_jnp.uint8 = "uint8"
    m_jnp.uint16 = "uint16"
    m_jnp.int64 = "int64"
    m_lax.bitcast_convert_type = fake.bitcast_convert_type
    for k, m in (("jax", m_jax), ("jax.numpy", m_jnp), ("jax.lax", m_lax)):
        monkeypatch.setitem(sys.modules, k, m)
    return fake


class FakeDistributedApi:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def initialize(self, **kwargs: Any) -> None:
        self.calls.append(dict(kwargs))


class FakeMultihostUtils:
    def __init__(self) -> None:
        self.sync_tags: List[str] = []

    def sync_global_devices(self, tag: str) -> None:
        self.sync_tags.append(tag)


class FakeMultiHostDevice:
    def __init__(
        self,
        dev_id: int,
        process_index: int,
        coords: Tuple[int, int, int] = (0, 0, 0),
        core: int = 0,
        platform: str = "tpu",
        device_kind: str = "TPU v6 lite",
    ) -> None:
        self.id = dev_id
        self.process_index = process_index
        self.coords = coords
        self.core_on_chip = core
        self.platform = platform
        self.device_kind = device_kind

    def __repr__(self) -> str:
        return f"FakeDev(id={self.id}, p={self.process_index})"


class FakeShard:
    def __init__(self, device: Any, index: Any, data: Any) -> None:
        self.device = device
        self.index = index
        self.data = data


class FakeMultiHostArray:
    def __init__(self, arr: Any, sharding: Any = None, device: Any = None) -> None:
        self._arr = np.asarray(arr)
        self.shape = self._arr.shape
        self.dtype = self._arr.dtype
        self.sharding = sharding
        self.device = device
        self.addressable_shards: List[FakeShard] = []

    def astype(self, dtype: Any) -> FakeMultiHostArray:
        return FakeMultiHostArray(self._arr.astype(dtype), sharding=self.sharding, device=self.device)

    def __array__(self) -> np.ndarray:
        return self._arr


class FakeMesh:
    def __init__(self, devices: Any, axis_names: Sequence[str], local_proc: Optional[int] = None) -> None:
        self.devices = np.asarray(devices, dtype=object)
        self.axis_names = tuple(axis_names)
        self._local_devs = (
            [d for d in self.devices.flat if d.process_index == local_proc]
            if local_proc is not None
            else list(self.devices.flat)
        )


class FakeNamedSharding:
    def __init__(self, mesh: FakeMesh, spec: Tuple[Any, ...], local_process_index: int = 0) -> None:
        self._mesh = mesh
        self.mesh = mesh
        self.spec = spec
        self.device_set = set(mesh.devices.flat)
        self.addressable_devices = [
            d for d in mesh.devices.flat if d.process_index == local_process_index
        ]
        self.is_fully_addressable = len(self.addressable_devices) == len(self.device_set)

    def addressable_devices_indices_map(self, full_shape: Sequence[int]) -> Dict[Any, Tuple[slice, ...]]:
        shape = tuple(int(x) for x in full_shape)
        ndim = len(shape)
        total = len(self.mesh.devices.flat)
        out: Dict[Any, Tuple[slice, ...]] = {}
        sharded_axis = next((idx for idx, ax in enumerate(self.spec) if ax is not None), None)
        local_proc = self.addressable_devices[0].process_index if self.addressable_devices else 0
        for r, d in enumerate(self.mesh.devices.flat):
            if d.process_index != local_proc:
                continue
            slices = [slice(None)] * ndim
            if sharded_axis is not None and ndim > sharded_axis:
                chunk = shape[sharded_axis] // total
                slices[sharded_axis] = slice(r * chunk, (r + 1) * chunk)
            out[d] = tuple(slices)
        return out

    def devices_indices_map(self, full_shape: Sequence[int]) -> Dict[Any, Tuple[slice, ...]]:
        del full_shape
        raise AssertionError("multi-host code must use addressable_devices_indices_map")


class FakeMultiHostJax:
    def __init__(self, devices: Sequence[FakeMultiHostDevice], local_process_index: int = 0) -> None:
        self.__version__ = "0.5.0"
        self.__name__ = "jax"
        self._devices = list(devices)
        self._local_process_index = local_process_index
        self.distributed = FakeDistributedApi()
        self.experimental = types.SimpleNamespace(multihost_utils=FakeMultihostUtils())
        self.device_put_calls: List[Tuple[Tuple[int, ...], Any]] = []
        self.make_array_calls: List[Tuple[Tuple[int, ...], int]] = []
        self.sharding = types.SimpleNamespace(
            Mesh=FakeMesh,
            NamedSharding=lambda mesh, spec: FakeNamedSharding(mesh, spec, local_process_index),
            PartitionSpec=lambda *a: tuple(a),
        )

    def process_count(self) -> int:
        return len({d.process_index for d in self._devices})

    def process_index(self) -> int:
        return self._local_process_index

    def device_get(self, x: Any) -> np.ndarray:
        return np.asarray(x)

    def jit(self, fn: Any, **kw: Any) -> Any:
        del kw
        return fn

    def default_device(self, dev: Any) -> Any:
        return contextlib.nullcontext(dev)

    def make_array_from_callback(self, shape: Sequence[int], sharding: Any, cb: Any) -> FakeMultiHostArray:
        del shape
        return FakeMultiHostArray(cb((slice(None),)), sharding=sharding)

    def block_until_ready(self, x: Any) -> Any:
        return x

    def devices(self) -> List[FakeMultiHostDevice]:
        return list(self._devices)

    def local_devices(self) -> List[FakeMultiHostDevice]:
        return [d for d in self._devices if d.process_index == self._local_process_index]

    def default_backend(self) -> str:
        return "tpu"

    def device_put(self, arr: Any, target: Any) -> FakeMultiHostArray:
        if type(target) is FakeNamedSharding:
            raise RuntimeError("multi-host jax.device_put(host_arr, NamedSharding) is illegal")
        if type(target) is FakeMultiHostDevice and target.process_index != self._local_process_index:
            raise RuntimeError(f"cannot device_put to non-addressable remote device {target}")
        self.device_put_calls.append((np.shape(arr), target))
        return FakeMultiHostArray(np.asarray(arr), device=target)

    def make_array_from_single_device_arrays(
        self, shape: Sequence[int], sharding: FakeNamedSharding, arrays: Sequence[Any]
    ) -> FakeMultiHostArray:
        if len(arrays) != len(sharding.addressable_devices):
            raise AssertionError(
                f"expected {len(sharding.addressable_devices)} addressable buffers, got {len(arrays)}"
            )
        idx_map = sharding.addressable_devices_indices_map(shape)
        full = np.zeros(shape, dtype=arrays[0].dtype)
        arr_obj = FakeMultiHostArray(full, sharding=sharding)
        shards = []
        for dev, buf in zip(sharding.addressable_devices, arrays):
            slc = idx_map[dev]
            full[slc] = np.asarray(buf)
            shards.append(FakeShard(dev, slc, buf))
        arr_obj._arr = full
        arr_obj.addressable_shards = shards
        self.make_array_calls.append((tuple(shape), len(arrays)))
        return arr_obj


class StrictAtSetter:
    def __init__(self, owner: StrictMultiHostArray) -> None:
        self._owner = owner

    def __getitem__(self, idx: Any) -> Any:
        owner = self._owner

        class _Setter:
            def set(self, val: Any, mode: Optional[str] = None) -> StrictMultiHostArray:
                arr = owner._host_np.copy()
                i = idx._host_np if type(idx) is StrictMultiHostArray else np.asarray(idx)
                v = val._host_np if type(val) is StrictMultiHostArray else np.asarray(val)
                if mode == "drop" and i.ndim == 1 and v.ndim >= 1:
                    valid = (i >= 0) & (i < arr.shape[0])
                    arr[i[valid]] = v[valid]
                else:
                    arr[i] = v
                return StrictMultiHostArray(
                    arr,
                    sharding=owner.sharding,
                    addressable=owner.is_fully_addressable,
                    single_device=owner._single_device,
                )

        return _Setter()


class StrictMultiHostArray:
    def __init__(
        self,
        host_np: Any,
        sharding: Any = None,
        addressable: bool = True,
        single_device: Any = None,
    ) -> None:
        self._host_np = np.asarray(host_np)
        self.shape = self._host_np.shape
        self.dtype = self._host_np.dtype
        self.sharding = sharding
        self.is_fully_addressable = addressable
        self._single_device = single_device
        self.at = StrictAtSetter(self)
        if sharding is not None and sharding._mesh is not None:
            self.addressable_shards = [
                types.SimpleNamespace(device=d, data=self._host_np, index=(slice(None),))
                for d in sharding.addressable_devices
            ]
        elif single_device is not None:
            self.addressable_shards = [
                types.SimpleNamespace(device=single_device, data=self._host_np, index=(slice(None),))
            ]
        else:
            self.addressable_shards = []

    def devices(self) -> set[Any]:
        if self.sharding is not None and self.sharding._mesh is not None:
            return set(self.sharding._mesh.devices.flat)
        if self._single_device is not None:
            return {self._single_device}
        return set()

    @property
    def device(self) -> Any:
        if not self.is_fully_addressable:
            raise RuntimeError("non-addressable multi-host array has no single .device")
        return self._single_device

    def __array__(self, dtype: Any = None) -> np.ndarray:
        if not self.is_fully_addressable:
            raise RuntimeError("direct np.array/np.asarray forbidden on non-addressable distributed array")
        return self._host_np.astype(dtype) if dtype is not None else self._host_np

    def __getitem__(self, item: Any) -> StrictMultiHostArray:
        idx = item._host_np if type(item) is StrictMultiHostArray else item
        return StrictMultiHostArray(
            self._host_np[idx],
            sharding=self.sharding,
            addressable=self.is_fully_addressable,
            single_device=self._single_device,
        )

    def reshape(self, *shape: Any) -> StrictMultiHostArray:
        if len(shape) == 1 and type(shape[0]) in (tuple, list):
            shape = tuple(shape[0])
        return StrictMultiHostArray(
            self._host_np.reshape(shape),
            sharding=self.sharding,
            addressable=self.is_fully_addressable,
            single_device=self._single_device,
        )

    def astype(self, dtype: Any) -> StrictMultiHostArray:
        return StrictMultiHostArray(
            self._host_np.astype(dtype),
            sharding=self.sharding,
            addressable=self.is_fully_addressable,
            single_device=self._single_device,
        )

    @property
    def T(self) -> StrictMultiHostArray:
        return StrictMultiHostArray(
            self._host_np.T,
            sharding=self.sharding,
            addressable=self.is_fully_addressable,
            single_device=self._single_device,
        )


class StrictNamedSharding(FakeNamedSharding):
    """NamedSharding for strict multi-host placement tests (always non-addressable across hosts)."""

    def __init__(self, mesh: FakeMesh, spec: Tuple[Any, ...]) -> None:
        local_proc = mesh._local_devs[0].process_index if mesh._local_devs else 0
        super().__init__(mesh, spec, local_process_index=local_proc)
        self.addressable_devices = list(mesh._local_devs)
        self.is_fully_addressable = False


def make_strict_jax(
    process_index: int = 1, num_processes: int = 4, devs_per_proc: int = 8
) -> Tuple[Any, List[FakeMultiHostDevice], List[FakeMultiHostDevice]]:
    all_devs = [
        FakeMultiHostDevice(p * devs_per_proc + i, p, device_kind="TPU v5")
        for p in range(num_processes)
        for i in range(devs_per_proc)
    ]
    local_devs = [d for d in all_devs if d.process_index == process_index]
    puts: List[Any] = []
    jits: List[Any] = []

    def device_put(x: Any, target: Any) -> StrictMultiHostArray:
        if type(target) is FakeMultiHostDevice:
            if target.process_index != process_index:
                raise RuntimeError(f"remote device_put forbidden: {target} on proc {process_index}")
            puts.append(("dev", target.id))
            arr = x._host_np if type(x) is StrictMultiHostArray else np.asarray(x)
            return StrictMultiHostArray(arr, addressable=True, single_device=target)
        puts.append(("sharding", target))
        arr = x._host_np if type(x) is StrictMultiHostArray else np.asarray(x)
        return StrictMultiHostArray(arr, sharding=target, addressable=False)

    def device_get(x: Any) -> np.ndarray:
        if type(x) is StrictMultiHostArray and not x.is_fully_addressable:
            raise RuntimeError("jax.device_get forbidden on non-addressable distributed array")
        return x._host_np if type(x) is StrictMultiHostArray else np.asarray(x)

    def jit(fn: Any, device: Any = None, **kw: Any) -> Any:
        del kw
        if device is not None and device.process_index != process_index:
            raise RuntimeError(f"remote jit(device={device}) forbidden on proc {process_index}")
        jits.append(device.id if device is not None else None)
        if device is None:
            return fn

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            res = fn(*args, **kwargs)
            if type(res) is np.ndarray:
                return StrictMultiHostArray(res, addressable=True, single_device=device)
            return res

        return _wrapped

    def default_device(dev: Any) -> Any:
        if dev.process_index != process_index:
            raise RuntimeError(f"remote default_device({dev}) forbidden on proc {process_index}")

        class _Ctx:
            def __enter__(self) -> Any:
                return dev

            def __exit__(self, *args: Any) -> bool:
                return False

        return _Ctx()

    def process_allgather(x: Any, tiled: bool = False) -> np.ndarray:
        del tiled
        return x._host_np if type(x) is StrictMultiHostArray else np.asarray(x)

    def make_array_from_callback(shape: Sequence[int], sharding: Any, cb: Any) -> StrictMultiHostArray:
        del shape
        return StrictMultiHostArray(cb((slice(None),)), sharding=sharding, addressable=False)

    def make_array_from_single_device_arrays(
        shape: Sequence[int], sharding: Any, arrays: Sequence[Any]
    ) -> StrictMultiHostArray:
        if not arrays:
            return StrictMultiHostArray(np.zeros(shape, dtype=np.float32), sharding=sharding, addressable=False)
        first = arrays[0]
        arr = first._host_np if type(first) is StrictMultiHostArray else np.asarray(first)
        if tuple(arr.shape) == tuple(int(d) for d in shape):
            return StrictMultiHostArray(arr, sharding=sharding, addressable=False)
        idx_map = sharding.addressable_devices_indices_map(shape)
        full = np.zeros(shape, dtype=arr.dtype)
        for dev, buf in zip(sharding.addressable_devices, arrays):
            slc = idx_map[dev]
            full[slc] = buf._host_np if type(buf) is StrictMultiHostArray else np.asarray(buf)
        return StrictMultiHostArray(full, sharding=sharding, addressable=False)

    sharding_mod = types.SimpleNamespace(
        Mesh=lambda devs, axes: FakeMesh(devs, axes, local_proc=process_index),
        NamedSharding=StrictNamedSharding,
        PartitionSpec=lambda *a: tuple(a),
    )
    exp_mod = types.SimpleNamespace(
        multihost_utils=types.SimpleNamespace(process_allgather=process_allgather)
    )
    fake_jax = types.SimpleNamespace(
        devices=lambda: list(all_devs),
        local_devices=lambda: list(local_devs),
        process_index=lambda: process_index,
        device_put=device_put,
        device_get=device_get,
        jit=jit,
        default_device=default_device,
        sharding=sharding_mod,
        experimental=exp_mod,
        make_array_from_callback=make_array_from_callback,
        make_array_from_single_device_arrays=make_array_from_single_device_arrays,
        block_until_ready=lambda x: x,
        _puts=puts,
        _jits=jits,
    )
    return fake_jax, all_devs, local_devs


def make_jax_modules(fake_jax: Any) -> Tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    j_mod = types.ModuleType("jax")
    j_mod.__path__ = []
    j_mod.devices = fake_jax.devices
    j_mod.local_devices = fake_jax.local_devices
    j_mod.process_index = fake_jax.process_index
    j_mod.device_put = fake_jax.device_put
    j_mod.device_get = fake_jax.device_get
    j_mod.jit = fake_jax.jit
    j_mod.default_device = fake_jax.default_device
    j_mod.sharding = fake_jax.sharding
    j_mod.experimental = fake_jax.experimental
    j_mod.make_array_from_callback = fake_jax.make_array_from_callback
    j_mod.make_array_from_single_device_arrays = fake_jax.make_array_from_single_device_arrays
    j_mod.block_until_ready = fake_jax.block_until_ready

    jnp_mod = types.ModuleType("jax.numpy")
    jnp_mod.zeros = lambda shape, dtype=None: np.zeros(shape, dtype=dtype)
    jnp_mod.zeros_like = lambda a: np.zeros_like(
        a._host_np if type(a) is StrictMultiHostArray else np.asarray(a)
    )
    jnp_mod.asarray = lambda a, dtype=None: np.asarray(a, dtype=dtype)
    jnp_mod.stack = lambda xs, axis=0: np.stack(
        [x._host_np if type(x) is StrictMultiHostArray else np.asarray(x) for x in xs],
        axis=axis,
    )
    jnp_mod.concatenate = np.concatenate
    jnp_mod.maximum = np.maximum
    jnp_mod.max = np.max
    jnp_mod.abs = np.abs
    jnp_mod.argmax = np.argmax
    jnp_mod.bfloat16 = np.float32
    jnp_mod.float8_e4m3fn = np.uint8
    jnp_mod.float32 = np.float32
    jnp_mod.int32 = np.int32
    jnp_mod.uint8 = np.uint8
    jnp_mod.uint16 = np.uint16

    lax_mod = types.ModuleType("jax.lax")
    lax_mod.bitcast_convert_type = lambda a, dt: a

    j_mod.numpy = jnp_mod
    j_mod.lax = lax_mod
    return j_mod, jnp_mod, lax_mod
