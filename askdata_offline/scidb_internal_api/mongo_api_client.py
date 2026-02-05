
import asyncio
from typing import Any, Dict, List, Optional, Set
from motor.motor_asyncio import AsyncIOMotorClient



# class ScidbMongoApi:
#     # Example: valid "status" values for logs
#     MD_LOGS_OK = {"done", "finished", "success"}


#     def __init__(self,client:AsyncIOMotorClient|str,src_db:str = "sdb") -> None:
#         # Allow both a connection string or an existing client
#         if isinstance(client, str):
#             self._client = AsyncIOMotorClient(client)  # create from URL
#         elif isinstance(client,AsyncIOMotorClient):
#             self._client = client
#         else:
#             raise ValueError(f"Incorrect value input type {type(client)}")

#         self.__src_db = src_db

#     @property
#     def src_db(self):
#         return self.__src_db
#     @property
#     def raw_client(self):
#         return self._client[self.src_db]
#    # 🔍 Generic find wrapper
#     async def find(
#         self,
#         collection: str,
#         query: Optional[Dict[str, Any]] = None,
#         projection: Optional[Dict[str, int]] = None,
#         limit: Optional[int] = None,
#     ) -> List[Dict[str, Any]]:
#         """
#         Perform an asynchronous find query on the given collection.

#         Args:
#             collection: The collection name.
#             query: MongoDB query filter.
#             projection: Fields to include or exclude.
#             limit: Optional max number of documents to return.

#         Returns:
#             A list of documents.
#         """
#         db = self._client[self.src_db]
#         cursor = db[collection].find(query or {}, projection)
#         if limit:
#             cursor = cursor.limit(limit)

#         results: List[Dict[str, Any]] = []
#         async for doc in cursor:
#             results.append(doc)
#         return results
    
#     # 🔍 Generic find_one wrapper
#     async def find_one(
#         self,
#         collection: str,
#         query: Optional[Dict[str, Any]] = None,
#         projection: Optional[Dict[str, int]] = None,
#     ) -> Optional[Dict[str, Any]]:
#         """
#         Perform an asynchronous find_one query on the given collection.

#         Args:
#             collection: The collection name.
#             query: MongoDB query filter.
#             projection: Fields to include or exclude.

#         Returns:
#             A single document as a dict, or None if not found.
#         """
#         db = self._client[self.src_db]
#         result = await db[collection].find_one(query or {}, projection)
#         return result
#     async def sample(self, collection:str, n: int = 5):
#         """Return N random documents from preprocessing_md_result."""
#         mdb = self._client[self.src_db]

#         pipeline = [{"$sample": {"size": n}}]
#         cursor = mdb[collection].aggregate(pipeline)
#         results = [doc async for doc in cursor]
#         return results
    
#     async def load_processed_fids(self) -> Set[str]:
#         """
#         Asynchronously load all processed FIDs from MongoDB collections.
#         """
#         processed: Set[str] = set()
#         mdb = self._client[self.src_db]

#         # Get all collection names asynchronously
#         colls = set(await mdb.list_collection_names())

#         # ✅ Check and fetch from preprocessing_md_logs
#         if "preprocessing_md_logs" in colls:
#             cursor = mdb["preprocessing_md_logs"].find(
#                 {"status": {"$in": list(self.MD_LOGS_OK)}},
#                 {"fid": 1, "_id": 0}
#             )
#             async for r in cursor:
#                 fid = r.get("fid")
#                 if fid:
#                     processed.add(str(fid))

#         # ✅ Check and fetch from sdb-tabular-result
#         if "sdb-tabular-result" in colls:
#             cursor = mdb["sdb-tabular-result"].find({}, {"fid": 1, "_id": 0})
#             async for r in cursor:
#                 fid = r.get("fid")
#                 if fid:
#                     processed.add(str(fid))

#         return processed

#     # ✅ Check in preprocessing_md_logs
#     async def check_file_id_preprocessing_md_logs(self, file_id: str) -> Optional[str]:
#         """
#         Check a single file_id in preprocessing_md_logs.
#         Returns the status string if found, otherwise None.
#         """
#         mdb = self._client[self.src_db]
#         if "preprocessing_md_logs" not in await mdb.list_collection_names():
#             return None

#         result = await mdb["preprocessing_md_logs"].find_one(
#             {"fid": file_id},
#             {"_id": 0, "status": 1}
#         )
#         return result.get("status") if result else None

#     # ✅ Check in sdb-tabular-result
#     async def check_file_id_tabular_result(self, file_id: str) -> bool:
#         """
#         Check if a single file_id exists in sdb-tabular-result.
#         Returns True if found, otherwise False.
#         """
#         mdb = self._client[self.src_db]
#         if "sdb-tabular-result" not in await mdb.list_collection_names():
#             return False

#         result = await mdb["sdb-tabular-result"].find_one(
#             {"fid": file_id},
#             {"_id": 0, "fid": 1}
#         )
#         return result is not None

#     # ✅ Optionally combine both checks
#     async def get_file_status(self, file_id: str) -> str:
#         """
#         Get the overall file processing status.
#         - Returns "tabular_result" if present in sdb-tabular-result
#         - Returns "md_logs:<status>" if present in preprocessing_md_logs
#         - Returns "not_found" otherwise
#         """
#         tabular_exists = await self.check_file_id_tabular_result(file_id)
#         if tabular_exists:
#             return "tabular_result"

#         md_status = await self.check_file_id_preprocessing_md_logs(file_id)
#         if md_status:
#             return f"md_logs:{md_status}"

#         return "not_found"
    
#     async def get_parquet_path_by_bid(self, bid: str, table: str) -> str:
#         """
#         获取 bid 对应 table 的 parquet 路径
#         """
#         mdb = self._client[self.src_db]
#         col_preprocessing = mdb["preprocessing_tablular_result"]
#         query = {"bid": bid, "table": table}
#         try:
#             result = await col_preprocessing.find_one(query)
#             if result is None:
#                 print(f"No document found for bid: {bid}, table: {table}")
#                 return ""
#             return result.get("parquet", "")
#         except Exception as e:
#             print(f"Error querying MongoDB: {str(e)}")
#             return ""

#     async def get_tables_by_bid(self, bid: str) -> List[str]:
#         """
#         获取 bid 对应的所有满足 parquet/statistics 条件的 table 列表
#         """
#         mdb = self._client[self.src_db]
#         col_preprocessing = mdb["preprocessing_tablular_result"]
#         query = {"bid": bid}
#         cursor = col_preprocessing.find(query)

#         tables: List[str] = []
#         async for result in cursor:
#             processing_results = result.get("results", {})
#             if (
#                 processing_results.get("parquet", False)
#                 and processing_results.get("statistics", False)
#             ):
#                 table_name = result.get("table")
#                 if table_name:
#                     tables.append(table_name)
#         return tables

#     async def get_statistics_path_by_bid(self, bid: str, table: str) -> str:
#         """
#         获取 bid 对应 table 的 statistics 路径
#         """
#         mdb = self._client[self.src_db]
#         col_preprocessing = mdb["preprocessing_tablular_result"]
#         query = {"bid": bid, "table": table}
#         try:
#             result = await col_preprocessing.find_one(query)
#             if result is None:
#                 print(f"No document found for bid: {bid}, table: {table}")
#                 return ""
#             return result.get("statistics", "")
#         except Exception as e:
#             print(f"Error querying MongoDB: {str(e)}")
#             return ""

#     async def get_dataset_info(
#         self, datasetId: str, version: str
#     ) -> Optional[Dict[str, Any]]:
#         """
#         获取数据集信息
#         """
#         mdb = self._client[self.src_db]
#         col_dataset = mdb["v4_dataset"]
#         query = {"dataSetId": datasetId, "version": version}
#         try:
#             dataset = await col_dataset.find_one(query)
#             if dataset is None:
#                 print(f"数据集ID:{datasetId},版本{version}未找到")
#                 return None
#             return dataset
#         except Exception as e:
#             print(f"Error querying MongoDB for dataset info: {str(e)}")
#             return None


#     async def find_md_path(self, md_file_bid: str) -> str|None:
#         md_result = ""

#         try: 
#             md_result = await self.find_one(
#                 "preprocessing_md_result",
#                 {"bid": md_file_bid}
#             )
#             if md_result and "md_path" in md_result:
#                 return md_result["md_path"]
#             else:
#                 print("md_file not found")
#         except Exception as e:
#             print(f"MongoDB 查询失败: md_file_bid={md_file_bid}, 错误: {e}")
        
#         return None


from pylib.scidb_lib.ds_api.online.mongo_api_client import ScidbMongoApi
