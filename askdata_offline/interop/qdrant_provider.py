from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, Mapping, Iterable, Awaitable
import json
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    ScrollResult,
    Record,
)

# ---------- Codec (payload serializer) ----------

PayloadSerializer = Callable[[Any], Mapping[str, Any]]
PayloadDeserializer = Callable[[Record], Any]
EmbeddingsEncoder =  Callable[[list[str]], Awaitable[list[Sequence[float]]]]
async def default_emb_encoder(x: list[str]) -> list[Sequence[float]]:
    # 模拟异步 embedding 计算
    return [[0, 0, 0, 0] for _ in x]

@dataclass(frozen=True)
class QdrantPayloadCodec:
    dumps: PayloadSerializer = lambda x: x
    loads: PayloadDeserializer = lambda x: x
    emb_encoder: EmbeddingsEncoder = default_emb_encoder


DEFAULT_QDRANT_CODECS: dict[str, QdrantPayloadCodec] = {
    # JSON passthrough (coerces to Mapping via JSON roundtrip if needed)
    "json_passthrough": QdrantPayloadCodec(
        dumps=lambda obj: (
            obj
            if isinstance(obj, Mapping)
            else json.loads(json.dumps(obj, ensure_ascii=False))
        ),
        loads=lambda payload: payload,
    ),
    # (optional) strict mapping-only
    "json_mapping_only": QdrantPayloadCodec(
        dumps=lambda obj: (
            obj
            if isinstance(obj, Mapping)
            else (_ for _ in ()).throw(TypeError("payload must be a Mapping"))
        ),
        loads=lambda payload: payload,
    ),
    # You can register more, e.g. a pydantic-aware codec:
    # "pydantic_DocMeta": QdrantPayloadCodec(
    #     dumps=lambda obj: obj.model_dump() if isinstance(obj, DocMeta) else DocMeta(**obj).model_dump(),
    #     loads=lambda payload: DocMeta(**payload),
    # ),
}

# ---------- Collection config ----------


@dataclass(frozen=True)
class QdrantInteractionConfig:
    key: str
    collection: str
    vector_size: int

    allow_write: bool = True
    distance: Distance = Distance.COSINE
    on_disk: bool = False
    shards: Optional[int] = None

    # use a codec key instead of embedding callables
    codec_key: str = "json_passthrough"


# ---------- Provider ----------


class QdrantProvider:
    """
    Multi-collection, typed wrapper around AsyncQdrantClient:
      - Register collections with schema + payload codec
      - Ensure/create on first use
      - Upsert/search/retrieve/delete helpers
    """

    def __init__(self, client: AsyncQdrantClient, readonly: bool = False):
        self._client = client
        assert isinstance(self._client, AsyncQdrantClient)

        self._configs: dict[str, QdrantInteractionConfig] = {}
        self._readonly = readonly

        # payload codec registry
        self._payload_codecs: dict[str, QdrantPayloadCodec] = dict(
            DEFAULT_QDRANT_CODECS
        )

    @property
    def client(self):
        return self._client

    # validate codec key on registration
    def register(self, cfg: QdrantInteractionConfig) -> None:
        if cfg.codec_key not in self._payload_codecs:
            raise KeyError(
                f'Unknown codec_key "{cfg.codec_key}" for config "{cfg.key}". '
                f"Registered: {self.registered_payload_codecs}"
            )
        self._configs[cfg.key] = cfg

    def _cfg(self, key: str) -> QdrantInteractionConfig:
        if key not in self._configs:
            raise KeyError(f"Unregistered configs: {key}")
        return self._configs[key]

    @property
    def registered_payload_codecs(self) -> tuple[str, ...]:
        return tuple(self._payload_codecs.keys())

    def register_payload_codec(self, key: str, codec: QdrantPayloadCodec) -> None:
        self._payload_codecs[key] = codec

    def _payload_codec(self, cfg: QdrantInteractionConfig) -> QdrantPayloadCodec:
        try:
            return self._payload_codecs[cfg.codec_key]
        except KeyError:
            raise KeyError(
                f'Unknown codec_key "{cfg.codec_key}". '
                f"Registered: {self.registered_payload_codecs}"
            )

    @property
    def read_only(self):
        return self._readonly

    # 1) strengthen write guard: global readonly + per-config allow_write
    def _ensure_writable(self, config_key: str) -> None:
        if self._readonly:
            raise RuntimeError(
                "QdrantProvider is in read-only mode; write operation not allowed."
            )
        cfg = self._cfg(config_key)
        if not cfg.allow_write:
            raise RuntimeError(
                f'Config "{config_key}" is read-only; write operation not allowed.'
            )

    # 2) ensure_collection must use the real collection name from the config
    async def ensure_collection(self, config_key: str) -> None:
        cfg = self._cfg(config_key)
        try:
            await self._client.get_collection(cfg.collection)
            return
        except Exception:
            self._ensure_writable(config_key=config_key)
            await self._client.create_collection(
                collection_name=cfg.collection,
                vectors_config=VectorParams(
                    size=cfg.vector_size,
                    distance=cfg.distance,
                    on_disk=cfg.on_disk,
                ),
                shard_number=cfg.shards,
            )

    def post_process_result(
        self, decode_func: PayloadDeserializer, result_list: list[Record]
    ):

        result = [decode_func(x) for x in result_list]

        return result

    # 3) scroll: fix param name & use cfg.collection
    async def scroll(
        self,
        config_key: str,
        limit: int = 100,
        offset: str | int | None = None,
        payload_filter: Optional[Mapping[str, Any]]|Filter = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> tuple[list[dict], str | int | None]:
        cfg = self._cfg(config_key)
        codec = self._payload_codec(cfg)
        await self.ensure_collection(config_key)

        qdrant_filter: Optional[Filter] = None
        if isinstance(payload_filter,Mapping):
            qdrant_filter = Filter(
                must=[
                    FieldCondition(key=k, match=MatchValue(value=v))
                    for k, v in payload_filter.items()
                ]
            )
        elif isinstance(payload_filter, Filter):
            qdrant_filter = payload_filter
        elif payload_filter is None:
            pass
        else:
            raise ValueError(f"Unsupported value type for payload_filter:{type(payload_filter)}")

        points, next_offset = await self._client.scroll(
            collection_name=cfg.collection,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            scroll_filter=qdrant_filter,
        )

        items: list[dict] = self.post_process_result(
            decode_func=codec.loads, result_list=points
        )
        return items, next_offset

    # 4) iter_points: align to config_key + delegate correctly
    async def iter_points(
        self,
        config_key: str,
        batch_size: int = 100,
        payload_filter: Optional[Mapping[str, Any]] = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ):
        offset = None
        while True:
            batch, offset = await self.scroll(
                config_key=config_key,
                limit=batch_size,
                offset=offset,
                payload_filter=payload_filter,
                with_payload=with_payload,
                with_vectors=with_vectors,
            )
            for item in batch:
                yield item
            if offset is None:
                break

    # ---- Core ops ----
    # 5) upsert: enforce write guard and use cfg.collection
    async def upsert(
        self,
        config_key: str,
        ids: Sequence[int | str],
        vectors: Sequence[Sequence[float]],
        payloads: Optional[Sequence[Any]] = None,
        wait: bool = False,
    ):
        self._ensure_writable(config_key=config_key)
        cfg = self._cfg(config_key)
        await self.ensure_collection(config_key)

        codec = self._payload_codec(cfg)
        points = (
            (
                PointStruct(id=i, vector=v)
                if payloads is None
                else PointStruct(id=i, vector=v, payload=codec.dumps(p))
            )
            for i, v, p in zip(ids, vectors, payloads or [])
        )

        return await self._client.upsert(
            collection_name=cfg.collection,
            points=list(points),
            wait=wait,
        )

    # 6) retrieve: use config_key + cfg.collection (remove bogus "score")
    async def retrieve(
        self,
        config_key: str,
        ids: Sequence[int | str],
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> list[dict]:
        cfg = self._cfg(config_key)
        codec = self._payload_codec(cfg)
        await self.ensure_collection(config_key)
        res = await self._client.retrieve(
            collection_name=cfg.collection,
            ids=list(ids),
            with_payload=with_payload,
            with_vectors=with_vectors,
        )
        out: list[dict] = self.post_process_result(
            decode_func=codec.loads, result_list=res
        )
        return out

    # 7) search: use config_key + cfg.collection
    async def search(
        self,
        config_key: str,
        query_vector: Sequence[float],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        payload_filter: Optional[Mapping[str, Any]] = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> list[dict]:
        cfg = self._cfg(config_key)
        codec = self._payload_codec(cfg)
        await self.ensure_collection(config_key)

        qdrant_filter: Optional[Filter] = None
        if payload_filter:
            qdrant_filter = Filter(
                must=[
                    FieldCondition(key=k, match=MatchValue(value=v))
                    for k, v in payload_filter.items()
                ]
            )

        res = await self._client.search(
            collection_name=cfg.collection,
            query_vector=list(query_vector),
            limit=limit,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            query_filter=qdrant_filter,
        )

        out: list[dict] = self.post_process_result(
            decode_func=codec.loads, result_list=res
        )
        return out
    
    async def search_by_query_text(self,
        config_key: str,
        query_str: str,
        limit: int = 10,
        score_threshold: Optional[float] = None,
        payload_filter: Optional[Mapping[str, Any]] = None,
        with_payload: bool = True,
        with_vectors: bool = False):
        cfg = self._cfg(config_key)
        codec = self._payload_codec(cfg)

        query_embed = await codec.emb_encoder([query_str])

        return await self.search(
            config_key=config_key,
            query_vector=query_embed[0],
            limit=limit,
            score_threshold=score_threshold,
            payload_filter=payload_filter,
            with_payload=with_payload,
            with_vectors=with_vectors
        )


    # 8) deletes/count/drop: use config_key + cfg.collection + write guard
    async def delete_by_ids(self, config_key: str, ids: Sequence[int | str]) -> None:
        self._ensure_writable(config_key=config_key)
        await self.ensure_collection(config_key)
        cfg = self._cfg(config_key)
        await self._client.delete(
            collection_name=cfg.collection,
            points_selector=list(ids),
        )

    async def delete_by_filter(
        self, config_key: str, payload_filter: Mapping[str, Any]
    ) -> None:
        self._ensure_writable(config_key=config_key)
        await self.ensure_collection(config_key)
        cfg = self._cfg(config_key)
        qdrant_filter = Filter(
            must=[
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in payload_filter.items()
            ]
        )
        await self._client.delete(
            collection_name=cfg.collection,
            points_selector=qdrant_filter,
        )

    async def count(self, config_key: str, exact: bool = False) -> int:
        await self.ensure_collection(config_key)
        cfg = self._cfg(config_key)
        res = await self._client.count(collection_name=cfg.collection, exact=exact)
        return res.count

    async def drop_collection(self, config_key: str) -> None:
        self._ensure_writable(config_key=config_key)
        cfg = self._cfg(config_key)
        await self._client.delete_collection(collection_name=cfg.collection)


# ---------- Example usage ----------

# client = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
# qp = QdrantProvider(client)
# qp.register(QdrantInteractionConfig(name="docs", vector_size=768, distance=Distance.COSINE))
# await qp.upsert("docs", ids=[1,2], vectors=[[...],[...]], payloads=[{"doc_id": "a"}, {"doc_id": "b"}])
# hits = await qp.search("docs", query_vector=[...], limit=5)
