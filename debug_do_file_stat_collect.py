import asyncio
from dotenv import load_dotenv
import os
from pathlib import Path
from pprint import pprint

# load variables from .env into environment
load_dotenv()

from askdata_offline.scidb_internal_api.n4j_api_client import ScidbN4JApi
from askdata_offline.scidb_internal_api.mongo_api_client import ScidbMongoApi
import datetime
from tqdm.asyncio import tqdm, tqdm_asyncio
from askdata_offline.async_run import run_async_safely
from askdata_offline.mcps.ad_info.tools import ds_online_qp
scidb_n4j_api = ScidbN4JApi(
    uri=os.getenv("N4J_URL"),
    user=os.getenv("N4J_USERNAME"),
    password=os.getenv("N4J_PASSWORD"),
)

scidb_mongo_api = ScidbMongoApi(client=os.getenv("MONGO_URL"))

global sqstat_db
sqstat_db = None
import aiosqlite



SQL_INSERT = """
INSERT INTO ds_file_type_stat (dataset_id, file_type, file_count, file_size)
VALUES (?, ?, ?, ?)
ON CONFLICT(dataset_id, file_type) DO NOTHING;
"""

CONCURRENCY = 8  # tune me

async def process_dataset(dataset_id, sqstat_db, scidb_n4j_api, sem):
    # quick skip check
    async with sqstat_db.cursor() as cursor:
        await cursor.execute(
            "SELECT 1 FROM ds_file_type_stat WHERE dataset_id = ? LIMIT 1",
            (dataset_id,),
        )
        if await cursor.fetchone():
            return []  # nothing to write

    # heavy work (bounded concurrency)
    async with sem:
        CYPHER = f"""
        CALL {{
          MATCH (d:Dataset {{datasetId: '{dataset_id}'}})-[:HAS_VERSION]->(v:Version)
          WITH d, v
          WITH d, collect(v)[0] AS v_latest
          MATCH (v_latest)-[:CONTAINS*1..20]->(f:File)
          RETURN d, f
        }}
        OPTIONAL MATCH (f)-[:REF_BLOB]->(b:Blob)
        WITH d, f, b,
          coalesce(
            toLower(f.suffix),
            CASE WHEN f.fileName IS NOT NULL AND f.fileName CONTAINS '.'
                 THEN toLower(last(split(f.fileName, '.'))) END,
            CASE WHEN b.location IS NOT NULL AND b.location CONTAINS '.'
                 THEN toLower(last(split(b.location, '.'))) END
          ) AS suffix,
          coalesce(toInteger(f.size), 0) AS fileSize
        WHERE f.datasetId IS NOT NULL
          AND (f.dir IS NULL OR f.dir = false)
          AND suffix IS NOT NULL
          AND size(suffix) < 8
        RETURN d.datasetId AS datasetId, suffix, count(*) AS file_count, sum(fileSize) AS file_size
        """
        rows = await scidb_n4j_api.fetch_all(cypher=CYPHER)

    # build params for executemany
    return [
        (
            dataset_id,
            r.get("suffix", "NULL"),
            int(r.get("file_count", 0) or 0),
            int(r.get("file_size", 0) or 0),
        )
        for r in rows
    ]

async def writer(queue, sqstat_db):
    # single writer; commit once per year (or tune to commit in chunks)
    await sqstat_db.execute("BEGIN;")
    try:
        while True:
            batch = await queue.get()
            if batch is None:
                break
            if batch:
                async with sqstat_db.cursor() as cursor:
                    await cursor.executemany(SQL_INSERT, parameters=batch)
            queue.task_done()
        await sqstat_db.execute("COMMIT;")
    except Exception:
        await sqstat_db.execute("ROLLBACK;")
        raise

async def process_year(year, sqstat_db, scidb_n4j_api, pbar):
    start_ts = datetime.datetime(year, 1, 1).timestamp()
    end_ts = datetime.datetime(year + 1, 1, 1).timestamp() - 1

    async with sqstat_db.cursor() as cursor:
        await cursor.execute(
            "SELECT dataset_id FROM latest_ds_info WHERE upload_stamp >= ? and upload_stamp <= ?",
            (start_ts, end_ts),
        )
        dataset_ids = [row[0] for row in (await cursor.fetchall())]

    sem = asyncio.Semaphore(CONCURRENCY)
    queue = asyncio.Queue()
    writer_task = asyncio.create_task(writer(queue, sqstat_db))

    # launch workers
    tasks = [asyncio.create_task(process_dataset(did, sqstat_db, scidb_n4j_api, sem))
             for did in dataset_ids]

    # drive progress as tasks complete
    # drive progress as tasks complete (no progress bar)
    for coro in asyncio.as_completed(tasks):
        params = await coro
        if params:
            await queue.put(params)
        pbar.update(1)

    # stop writer & wait
    await queue.put(None)
    await writer_task

async def main(scidb_n4j_api):
    sqstat_db = await aiosqlite.connect("data/temp/dataset_stat_analysis.db")
    # total progress across all datasets
    async with sqstat_db.cursor() as cursor:
        await cursor.execute("SELECT count(DISTINCT dataset_id) FROM latest_ds_info")
        total_ds_count = (await cursor.fetchone())[0]

    with tqdm(total=total_ds_count, desc="All datasets") as pbar:
        for year in range(1990, 2026):
            await process_year(year, sqstat_db, scidb_n4j_api, pbar)


if __name__ == "__main__":
    run_async_safely(main(scidb_n4j_api=scidb_n4j_api))