
from __future__ import annotations
import json
import time
from typing import ClassVar, Optional
import redis.asyncio as redis
import os
from dataclasses import dataclass, field

from dataclasses import dataclass
from typing import Any, Optional, Dict, Callable
import os, json, time
import redis.asyncio as redis

# ---------- Type definitions ----------

# Optional (de)serialization hooks per type (defaults to JSON).
# codecs operate on bytes
Serializer = Callable[[Any], bytes]
Deserializer = Callable[[bytes], Any]

@dataclass(frozen=True)
class RedisCacheCodec:
    dumps: Serializer
    loads: Deserializer


# Common codecs for Redis (bytes on the wire)

def _to_bytes_like(x) -> bytes:
    if isinstance(x, (bytes, bytearray, memoryview)):
        return bytes(x)
    raise TypeError(f"Expected bytes-like, got {type(x).__name__}")

DEFAULT_CODEC_MAP: dict[str, RedisCacheCodec] = {
    # JSON (UTF-8)
    "json_default": RedisCacheCodec(
        dumps=lambda obj: json.dumps(obj, ensure_ascii=False).encode(),
        loads=lambda b: json.loads(b.decode()),
    ),

    # Plain UTF-8 text
    "text_utf8": RedisCacheCodec(
        dumps=lambda s: str(s).encode(),
        loads=lambda b: b.decode(),
    ),

    # Raw bytes passthrough
    "bytes": RedisCacheCodec(
        dumps=lambda x: _to_bytes_like(x),
        loads=lambda b: b,  # return bytes
    ),

    # Integer
    "int": RedisCacheCodec(
        dumps=lambda x: str(int(x)).encode("ascii"),
        loads=lambda b: int(b.decode("ascii")),
    ),

    # Float
    "float": RedisCacheCodec(
        # repr preserves precision and is ASCII
        dumps=lambda x: repr(float(x)).encode("ascii"),
        loads=lambda b: float(b.decode("ascii")),
    ),

    # JSON compressed with gzip (good for large payloads)
    "json_gzip": RedisCacheCodec(
        dumps=lambda obj: __import__("gzip").compress(
            json.dumps(obj, ensure_ascii=False).encode("utf-8")
        ),
        loads=lambda b: json.loads(__import__("gzip").decompress(b).decode("utf-8")),
    ),

    # MessagePack (compact & fast; requires `msgpack` package)
    "msgpack": RedisCacheCodec(
        dumps=lambda obj: __import__("msgpack").packs(obj, use_bin_type=True),
        loads=lambda b: __import__("msgpack").unpackb(b, raw=False),
    ),

    # Pickle (Python-only objects; beware untrusted data)
    "pickle": RedisCacheCodec(
        dumps=lambda obj: __import__("pickle").dumps(obj),
        loads=lambda b: __import__("pickle").loads(b),
    ),
}

@dataclass(frozen=True)
class CacheTypeConfig:
    name: str
    key_prefix: str
    index_key: str
    ttl_seconds: int = 86400
    max_items: int = 10000
    codec_key:str = "json_default"


# ---------- Provider ----------


class RedisCacheProvider:
    """
    A generic, multi-type cache provider.

    Features:
    - Register multiple logical cache "types" with independent TTL and max limits.
    - Namespaced keys: <key_prefix>:<object_id>.
    - Recency index per type via ZSET for pruning oldest first.
    - Pluggable codecs per type (default JSON).
    """

    def __init__(self, client: redis.Redis):
        self._r = client
        self.redis_client_check(client=client)
        self._types: dict[str, CacheTypeConfig] = {}

        self._codecs: dict[str, RedisCacheCodec] = dict(DEFAULT_CODEC_MAP.items())

    @staticmethod
    def redis_client_check(client:redis.Redis):
        assert isinstance(client, redis.Redis)

        # Inspect decode_responses flag
        decode_flag = client.connection_pool.connection_kwargs.get("decode_responses", False) 

        # Example: force bytes-only mode
        if decode_flag:
            raise AssertionError("Redis client must be created with decode_responses=False")

    @property
    def registered_types(self):
        return tuple(self._types.keys())

    # strengthen register_type to validate codec existence
    def register_type(self, cfg: CacheTypeConfig) -> None:
        if cfg.codec_key not in self._codecs:
            raise KeyError(
                f'Unknown codec_key "{cfg.codec_key}" for type "{cfg.name}". '
                f"Registered: {self.registered_codecs}"
            )
        self._types[cfg.name] = cfg

    def _cfg(self, type_name: str) -> CacheTypeConfig:
        return self._types[type_name]

    # add this in the class
    @property
    def registered_codecs(self):
        return tuple(self._codecs.keys())

    def register_codec(self, key: str, codec: RedisCacheCodec) -> None:
        self._codecs[key] = codec

    def _codec(self, cfg: CacheTypeConfig) -> RedisCacheCodec:
        try:
            return self._codecs[cfg.codec_key]
        except KeyError:
            raise KeyError(
                f'Unknown codec_key "{cfg.codec_key}". '
                f"Registered: {self.registered_codecs}"
            )

    def _make_obj_key(self, cfg: CacheTypeConfig, obj_id: str) -> str:
        return f"{cfg.key_prefix}:{obj_id}"

    # use the registry in get/set
    async def get(self, type_name: str, obj_id: str) -> Any:
        cfg = self._cfg(type_name)
        key = self._make_obj_key(cfg, obj_id)
        raw = await self._r.get(key)
        return None if raw is None else self._codec(cfg).loads(raw)

    async def set(self, type_name: str, obj_id: str, value: Any) -> None:
        cfg = self._cfg(type_name)
        key = self._make_obj_key(cfg, obj_id)
        now = int(time.time())
        await self._r.set(key, self._codec(cfg).dumps(value), ex=cfg.ttl_seconds)
        await self._r.zadd(cfg.index_key, {obj_id: now})
        await self._prune_if_needed(cfg)
    async def _prune_if_needed(self, cfg: CacheTypeConfig) -> None:
        length = await self._r.zcard(cfg.index_key)
        if length > cfg.max_items:
            num_to_delete = length - cfg.max_items
            old_ids = await self._r.zrange(cfg.index_key, 0, num_to_delete - 1)
            if old_ids:
                await self._r.zrem(cfg.index_key, *old_ids)
                keys = [self._make_obj_key(cfg, i) for i in old_ids]
                await self._r.delete(*keys)
