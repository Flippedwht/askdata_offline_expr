import datetime
import os
from pathlib import Path

from langchain_qdrant import QdrantVectorStore

from ...interop.qdrant_translator import QdrantTranslator
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from askdata_offline.interop.qdrant_provider import (
    QdrantPayloadCodec,
    QdrantInteractionConfig,
    QdrantProvider,
)
from qdrant_client import AsyncQdrantClient, QdrantClient
from askdata_offline.info_providers.ds_meta_process import deal_metadata

from pylib.langgraph_utils.llm_provider import OpenAICompatibleEmbeddings
from ..shared import llmp


global qp1, qp2
qp1 = None
qp2 = None
embedder1 = OpenAICompatibleEmbeddings(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=os.getenv("ALI_API_KEY"),
    ndim=1024,
    model="text-embedding-v3",
)

embedder2 = OpenAICompatibleEmbeddings(
    base_url=os.getenv("CSTCLOUD_API_BASE"),
    api_key=os.getenv("CSTCLOUD_API_KEY"),
    ndim=4096,
)


def init_qp():
    global qp1, qp2

    if qp1 is None:

        qp1 = QdrantProvider(
            client=AsyncQdrantClient(
                url=os.getenv("QDRANT_URL"),
                api_key=os.getenv("QDRANT_APIKEY", ""),
                timeout=20,
            ),
            readonly=True,
        )

        async def qp1_ds_info_encoder(docs: list[str]):
            result = await embedder1.aembed_documents(docs)
            return result

        qp1.register_payload_codec(
            key="dataset_info",
            codec=QdrantPayloadCodec(
                loads=lambda x: deal_metadata(x.payload["metadata"]),
                emb_encoder=qp1_ds_info_encoder,
            ),
        )
        qp1.register(
            cfg=QdrantInteractionConfig(
                key="dataset_info",
                collection="Offline_data",
                vector_size=1024,
                allow_write=False,
                codec_key="dataset_info",
            )
        )

    if qp2 is None:

        qp2 = QdrantProvider(
            client=AsyncQdrantClient(
                url=os.getenv("QDRANT2_URL"),
                api_key=os.getenv("QDRANT2_APIKEY", ""),
                timeout=20,
            ),
            readonly=True,
        )

        async def qp2_mmlu_encoder(docs: list[str]):
            result = await embedder2.aembed_documents(docs)
            return result

        qp2.register_payload_codec(
            key="mmlu",
            codec=QdrantPayloadCodec(loads=lambda x: x, emb_encoder=qp2_mmlu_encoder),
        )
        qp2.register(
            cfg=QdrantInteractionConfig(
                key="mmlu",
                collection="MMLU_v0",
                vector_size=4096,
                allow_write=False,
                codec_key="mmlu",
            )
        )


init_qp()


async def get_dataset_info_by_dsid(dataset_id: str):
    global qp1
    if qp1 is None:
        init_qp()

    result, next_offset = await qp1.scroll(
        config_key="dataset_info",
        limit=1,
        payload_filter={"metadata.dataSetId": dataset_id},
    )

    return result[0] if len(result) > 0 else None



mmlu_attribute_info = [
    AttributeInfo(
        name="OpenAlex_subject",
        description="The domain for this question.",
        type="string",
    )
]
mmlu_vectorstore = QdrantVectorStore(
    client=QdrantClient(
                url=os.getenv("QDRANT2_URL"),
                api_key=os.getenv("QDRANT2_APIKEY", ""),
                timeout=20,
            ),
    collection_name="MMLU_v0",
    embedding=embedder2,
)
mmlu_documentation="" \
"This is a database for all kinds of academic questions and answer for them."

async def run_self_query_retrieve(
    query: str,
    vs: QdrantVectorStore,
    document_content_description: str,
    metadata_field_info: list[AttributeInfo],
    sample_k: int = 20,
    metadata_key:str = "metadata"
):
    try:
        llm = llmp.default_llm
        retriever = SelfQueryRetriever.from_llm(
            llm,
            vs,
            document_content_description,
            metadata_field_info,
            verbose=True,
            structured_query_translator=QdrantTranslator(metadata_key=metadata_key),
            search_kwargs={"k": sample_k},
        )
        return await retriever.ainvoke(query)
    except Exception as e:
        print(f"[警告] SelfQueryRetriever 失败，使用普通向量检索: {e}")
        fallback_retriever = vs.as_retriever(search_kwargs={"k": sample_k})
        return await fallback_retriever.ainvoke(query)


