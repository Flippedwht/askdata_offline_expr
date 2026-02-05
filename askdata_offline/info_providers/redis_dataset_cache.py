import json
import time
from typing import Optional
from ..interop.redis_cacher import CacheTypeConfig, RedisCacheCodec, RedisCacheProvider
import redis.asyncio as redis
import os
# 配置参数
REDIS_DATASET_PREFIX = "scidb:rag:dataset_meta"
REDIS_DATASET_INDEX_KEY = "scidb:rag:dataset_meta_keys"  # zset 索引
REDIS_DATASET_TTL = 86400  # 24小时
REDIS_DATASET_MAX = 10000

if False:
    redis_conn = redis.Redis(
        host=os.getenv("REDIS_URL", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        db=0,
        username=os.getenv("REDIS_USERNAME"),
        password=os.getenv("REDIS_PASSWORD"),
        decode_responses=True  # 自动将结果解码为字符串
    )

if False:
    redis_conn = redis.from_url(url=os.getenv("REDIS_URL"), decode_responses=True)

    def dataset_key(dataset_id: str) -> str:
        return f"{REDIS_DATASET_PREFIX}:{dataset_id}"


    async def get_cached_dataset(dataset_id: str) -> Optional[dict]:
        """从 Redis 获取已缓存的数据集 metadata"""
        key = dataset_key(dataset_id)
        cached = await redis_conn.get(key)
        if cached:
            return json.loads(cached)
        return None


    async def cache_dataset(dataset_id: str, metadata: dict):
        """缓存数据集 metadata，并控制缓存上限"""
        key = dataset_key(dataset_id)

        # Step 1: 写入缓存（带 TTL）
        await redis_conn.set(key, json.dumps(metadata, ensure_ascii=False), ex=REDIS_DATASET_TTL)

        # Step 2: 加入 zset 索引（score 为当前时间戳）
        now = int(time.time())
        await redis_conn.zadd(REDIS_DATASET_INDEX_KEY, {dataset_id: now})

        # Step 3: 检查 zset 长度，超过最大值就删除最旧的
        length = await redis_conn.zcard(REDIS_DATASET_INDEX_KEY)
        if length > REDIS_DATASET_MAX:
            # 多余的要删掉（保留后面的）
            num_to_delete = length - REDIS_DATASET_MAX
            old_ids = await redis_conn.zrange(REDIS_DATASET_INDEX_KEY, 0, num_to_delete - 1)

            if old_ids:
                # 删除 zset 中对应元素
                await redis_conn.zrem(REDIS_DATASET_INDEX_KEY, *old_ids)

                # 删除对应缓存 key
                keys_to_delete = [dataset_key(i) for i in old_ids]
                await redis_conn.delete(*keys_to_delete)
    
    pass


# ---------- Client setup & Example registration ----------

# Prefer a single env var with full URL so we can keep using asyncio client.
# Example: redis://localhost:6379/0
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# create one global/shared asyncio client
redis_client = redis.from_url(REDIS_URL, decode_responses=False)

dsinfo_cacher = RedisCacheProvider(redis_client)
 
# Register your original "dataset_meta" type
dsinfo_cacher.register_type(
    CacheTypeConfig(
        name="dataset_meta",
        key_prefix="scidb:rag:dataset_meta",
        index_key="scidb:rag:dataset_meta_keys",
        ttl_seconds=int(os.getenv("REDIS_DATASET_TTL", "86400")),
        max_items=int(os.getenv("REDIS_DATASET_MAX", "10000")),
    )
)

# (Optional) register more types with their own TTL and limits
# cache.register_type(CacheTypeConfig(
#     name="user_profile",
#     key_prefix="scidb:rag:user_profile",
#     index_key="scidb:rag:user_profile_keys",
#     ttl_seconds=3600,
#     max_items=50000,
# ))

# ---------- Convenience wrappers (compat with your previous helpers) ----------

async def get_cached_dataset(dataset_id: str) -> Optional[dict]:
    return await dsinfo_cacher.get("dataset_meta", dataset_id)

async def cache_dataset(dataset_id: str, metadata: dict) -> None:
    await dsinfo_cacher.set("dataset_meta", dataset_id, metadata)

