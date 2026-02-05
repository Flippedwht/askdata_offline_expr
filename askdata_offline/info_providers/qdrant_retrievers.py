import asyncio
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import DashScopeEmbeddings
from qdrant_client import QdrantClient,AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
import os
import datetime
import json
import math
from askdata_offline.info_providers.ds_meta_process import deal_metadata
from .redis_dataset_cache import get_cached_dataset, cache_dataset
metadata_field_info_defult=[
    AttributeInfo(
        name="cstr",
        description="The CSTR identifer of dataset",
        type="string",
    ),
    AttributeInfo(
        name="titleEn",
        description="The Title  of dataset in English",
        type="string",
    ),
    AttributeInfo(
        name="titleZh",
        description="The Title  of dataset in Chinese",
        type="string",
    ),
    AttributeInfo(
        name="introductionEn",
        description="The introduction or abstract of dataset in English",
        type="string",
    ),
    AttributeInfo(
        name="introductionZh",
        description="The introduction or abstract of dataset in Chinese",
        type="string",
    ),
    AttributeInfo(
        name="dataSetPublishDate",
        description="The publication date of the dataset",
        type="date",
    ),
]
metadata_field_info_sdb = metadata_field_info_defult + [
    AttributeInfo(
        name="keywords",
        description="The keywords of dataset",
        type="array of strings",
    ),
]
metadata_field_info_pangaea = metadata_field_info_defult + [
    AttributeInfo(
        name="keywordEn",
        description="The keywords of dataset'",
        type="array of strings",
    ),
    AttributeInfo(
        name="taxonomy_nameEn",
        description="The taxonomy or subject of dataset in English",
        type="array of strings",
    ),
    AttributeInfo(
        name="taxonomy_nameZh",
        description="The taxonomy or subject of dataset in Chinese",
        type="array of strings",
    ),
]
current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
document_content_description = f"Brief summary of dataset. current time is {current_time}"

embeddings = DashScopeEmbeddings(
    model="text-embedding-v3", dashscope_api_key=os.getenv("ALI_API_KEY")
)


client = QdrantClient(
    url=os.getenv("QDRANT_URL","http://localhost:6333"),
    api_key=os.getenv("QDRANT_APIKEY",""),
    timeout=20
)    

client_async = AsyncQdrantClient(
    url=os.getenv("QDRANT_URL","http://localhost:6333"),
    api_key=os.getenv("QDRANT_APIKEY",""),
    timeout=20
)


def create_qdrant_vectorstore(collection_name: str,metadata_field_info:list):
    vs = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    return {"vectorstore": vs, "collection_name": collection_name,"metadata_field_info":metadata_field_info}


vectorstore_defs = [
    ("vs_scidb", os.getenv("QDRANT_COLLECTION_NAME", "sdb_rag"),metadata_field_info_sdb),
    ("vs_pangu", os.getenv("QDRANT_COLLECTION_NAME_1", "pangaea_rag"),metadata_field_info_pangaea),
    ("vs_sdb", os.getenv("QDRANT_COLLECTION_NAME_2", "sdb_100w"),metadata_field_info_defult),
    ("vs_offline", os.getenv("QDRANT_COLLECTION_NAME_3", "Offline_data"),metadata_field_info_defult),
]

all_vectorstores = {
    name: create_qdrant_vectorstore(collection_name, metadata_field_info)
    for name, collection_name, metadata_field_info in vectorstore_defs
}

selected_vectorstores={
    "vs_scidb",
    "vs_pangu",
    "vs_sdb",
    "vs_offline"
    # "vs_offline"
}





async def qdrant_search_async(collection_name: str, search_key: str, search_value: str):
    scroll_res, _ = await client_async.scroll(
        collection_name=collection_name,
        limit=1,
        with_payload=True,
        with_vectors=False,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key=f'metadata.{search_key}',
                    match=MatchValue(value=search_value)
                )
            ]
        )
    )
    if not scroll_res:
        return None
    else:
        return scroll_res[0]

def check_filter(metadata: dict) -> bool:
    required_keys = {"title", "introduction", "keywords","version", "count", "url","dataSetPublishDate"}
    return required_keys.issubset(metadata.keys())

async def get_dataset_info_async_old(dataset_id: str):
    cached = await get_cached_dataset(dataset_id)
    if cached and check_filter(cached):
        return cached

    collections =[all_vectorstores[key]["vectorstore"].collection_name for key in selected_vectorstores]

    # collections = [collection_name for _, collection_name, _ in vectorstore_defs]

    async def search_one(collection):
        point = await qdrant_search_async(collection, "dataSetId", dataset_id)
        if point:
            metadata = point.payload.get("metadata", {})
            if metadata:
                return deal_metadata(metadata)
        return None

    # ✅ 并发跑所有 collection
    # tasks = [search_one(c) for c in collections]
    tasks = [asyncio.create_task(search_one(c)) for c in collections]
    for coro in asyncio.as_completed(tasks):
        filtered = await coro
        if filtered:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await cache_dataset(dataset_id, filtered)
            return filtered

    if cached:
        return cached

    return None


async def get_dataset_info_async(dataset_id: str):
    point = await qdrant_search_async("Offline_data_1k", "dataSetId", dataset_id)
    if point:
        metadata = point.payload.get("metadata", {})
        if metadata:
            return deal_metadata(metadata)
    return None



# def extract_k_with_llm(query: str, default_k=5) -> int:
#     prompt = f"请从下面用户请求中提取用户希望推荐的数据集数量，只输出整数，没提数量就输出 {default_k}。\n\n用户请求: {query}"
#     num_text = llm([HumanMessage(content=prompt)]).content.strip()
#     return int(num_text)


# retriever = SelfQueryRetriever.from_llm(
#     llm, 
#     vectorstore, 
#     document_content_description, 
#     metadata_field_info, 
#     verbose=True, 
#     structured_query_translator = QdrantTranslator(metadata_key='metadata'),
#     search_kwargs={"k": 10}
# )

# query = "I want to find datasets of Tibetan Plateau  which published in 2023"
# query = "I want to find datasets about China"
# query = "2021年后空间相关的数据"
# query = "I want to find datasets of Tibetan Plateau which published in 2020"
# query = "I want to find datasets about Diabetic peripheral neuropathy which author is Wang"
# # query = "I want to find datasets about Diabetic peripheral neuropathy"
# results =retriever.get_relevant_documents(query )
# results =retriever.invoke(query)
# for result in results:
#     print(result.metadata.get("doi", "DOI not found"))
    # print(result.metadata)

# filter_json = retriever._vectorstore._build_filter(retriever.llm_chain, query)
# print("\nQdrant 查询 JSON:")
# print(filter_json)
