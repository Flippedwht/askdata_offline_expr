
import os
from qdrant_client import AsyncQdrantClient

from ...info_providers.qdrant_retrievers import deal_metadata

from ...interop.qdrant_provider import QdrantInteractionConfig, QdrantPayloadCodec, QdrantProvider

ds_qp = QdrantProvider(
    client=AsyncQdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_APIKEY", ""),
        timeout=20,
    ),
    readonly=True,
)
ds_qp.register_payload_codec(
    key="dataset_info",
    codec=QdrantPayloadCodec(loads=lambda x: deal_metadata(x.payload["metadata"])),
)
ds_qp.register(
    cfg=QdrantInteractionConfig(
        key="dataset_info",
        collection="Offline_data",
        vector_size=1024,
        allow_write=False,
        codec_key="dataset_info",
    )
)



ds_online_qp = QdrantProvider(
    client=AsyncQdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_APIKEY", ""),
        timeout=20,
    ),
    readonly=True,
)
ds_online_qp.register_payload_codec(
    key="dataset_info",
    codec=QdrantPayloadCodec(loads=lambda x: x),
)
ds_online_qp.register(
    cfg=QdrantInteractionConfig(
        key="dataset_info",
        collection="sdb_100w_v1",
        vector_size=1024,
        allow_write=False,
        codec_key="dataset_info",
    )
)

