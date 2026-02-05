import os
import csv
import json
import time
from typing import Dict, Set, List, Tuple, Optional

from tqdm import tqdm
from qdrant_client import QdrantClient
from neo4j import GraphDatabase
from pymongo import MongoClient
from collections import defaultdict

# ======= 放在文件前面 import 后 =======
from typing import Iterable

def chunked(seq: Iterable[str], size: int) -> Iterable[list]:
    buf = []
    for x in seq:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf

MONGO_DATASET_META_CANDIDATES_FALLBACK = [
    "sdb-cstrverify-data",
    "sadrZh",
    "sadrEn",
    "recycle_dataset_zh",
    "recycle_dataset_en",
    "personal_dataset_en"
]

def _subject_from_doc(doc: dict | None) -> str | None:
    if not doc:
        return None
    tax = doc.get("taxonomy")
    if isinstance(tax, list) and tax:
        first = tax[0]
        if isinstance(first, dict):
            nm = first.get("nameEn") or first.get("nameZh")
            if nm:
                return str(nm)
        else:
            return str(first)
    elif isinstance(tax, dict):
        nm = tax.get("nameEn") or tax.get("nameZh")
        if nm:
            return str(nm)
    if doc.get("dataType"):
        return str(doc["dataType"])
    return None

def build_subject_map(mdb, dataset_ids: list[str], batch_size: int = 2000) -> dict[str, str]:
    """
    优先从 v4_dataset.taxonomy 批量取 subject；对缺失的再按候选集合回退，同样批量取。
    只对传入的 dataset_ids 查询，避免全表扫描。
    """
    colls = set(mdb.list_collection_names())
    subj: dict[str, str] = {}

    # 1) v4_dataset 优先
    if "v4_dataset" in colls:
        for batch in chunked(dataset_ids, batch_size):
            cur = mdb["v4_dataset"].find(
                {"$or": [{"dataSetId": {"$in": batch}}, {"datasetId": {"$in": batch}}]},
                {"taxonomy": 1, "dataType": 1, "dataSetId": 1, "datasetId": 1},
            )
            for doc in cur:
                did = str(doc.get("dataSetId") or doc.get("datasetId") or "")
                name = _subject_from_doc(doc)
                if did and name and did not in subj:
                    subj[did] = name

    # 2) 回退集合（只处理还没命中的）
    remain = [d for d in dataset_ids if d not in subj]
    if remain:
        for coll in MONGO_DATASET_META_CANDIDATES_FALLBACK:
            if coll not in colls:
                continue
            for batch in chunked(remain, batch_size):
                cur = mdb[coll].find(
                    {"$or": [{"dataSetId": {"$in": batch}}, {"datasetId": {"$in": batch}}]},
                    {"taxonomy": 1, "dataType": 1, "dataSetId": 1, "datasetId": 1},
                )
                for doc in cur:
                    did = str(doc.get("dataSetId") or doc.get("datasetId") or "")
                    name = _subject_from_doc(doc)
                    if did and name and did not in subj:
                        subj[did] = name
            remain = [d for d in remain if d not in subj]
            if not remain:
                break
    return subj


## ================


# ---------------------- env helpers ----------------------
def getenv(name: str, default: Optional[str] = None) -> Optional[str]:
    v = os.getenv(name, default)
    if v is not None and v == "":
        return None
    return v

def get_qdrant_collections_from_env(max_slots: int = 20) -> list[str]:
    """
    读取 QDRANT_COLLECTION_NAME、QDRANT_COLLECTION_NAME_1.._N，返回非空的集合名列表（按编号排序）。
    只用 os.getenv，不遍历 os.environ。
    """
    cols: list[str] = []
    base = getenv("QDRANT_COLLECTION_NAME")
    if base:
        cols.append(base)
    for i in range(1, max_slots + 1):
        v = getenv(f"QDRANT_COLLECTION_NAME_{i}")
        if v:
            cols.append(v)
    return cols


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

# ---------------------- Qdrant ----------------------
def scroll_qdrant_datasets(qd: QdrantClient, collection: str, limit_per_col: Optional[int] = None) -> Set[str]:
    """
    返回该 collection 中出现的 datasetId（兼容 dataSetId/datasetId，支持在 payload.metadata 或 payload 顶层）
    """
    dsids: Set[str] = set()
    offset = None
    seen = 0
    batch = 2000
    with tqdm(desc=f"Qdrant scan {collection}", unit="pts") as pbar:
        while True:
            lim = batch
            if limit_per_col is not None:
                lim = min(lim, max(0, limit_per_col - seen))
                if lim <= 0:
                    break
            points, next_offset = qd.scroll(
                collection_name=collection,
                limit=lim,
                with_vectors=False,
                with_payload=True,
                offset=offset
            )
            if not points:
                break
            for pt in points:
                payload = pt.payload or {}
                meta = payload.get("metadata") or payload.get("meta") or {}
                cand = (
                    (meta.get("dataSetId") if isinstance(meta, dict) else None) or
                    (meta.get("datasetId") if isinstance(meta, dict) else None) or
                    payload.get("dataSetId") or
                    payload.get("datasetId")
                )
                if isinstance(cand, (str, int)):
                    dsids.add(str(cand))
            seen += len(points)
            pbar.update(len(points))
            if next_offset is None:
                break
            offset = next_offset
    return dsids

# ---------------------- Neo4j ----------------------
NEO4J_FILES_CYPHER = """
MATCH (f:File)
WHERE f.datasetId = $datasetId
RETURN
  f.id AS fid,
  toLower(coalesce(f.suffix, '')) AS suffix
"""

def get_dataset_files(session, dataset_id: str) -> List[Tuple[str, str]]:
    rows = session.run(NEO4J_FILES_CYPHER, datasetId=dataset_id).data()
    out: List[Tuple[str, str]] = []
    for r in rows:
        fid = r.get("fid")
        suffix = (r.get("suffix") or "").lower()
        if fid:
            if suffix and not suffix.startswith("."):
                suffix = "." + suffix
            out.append((str(fid), suffix))
    return out

# ---------------------- 表格/类型判定（仅用后缀） ----------------------
TABLE_EXTS = {".h5", ".csv", ".xlsx", ".xls", ".tsv", ".sav", ".parquet", ".ods"}

def is_pdf_suffix(suffix: str) -> bool:
    return suffix == ".pdf"

def is_table_suffix(suffix: str) -> bool:
    return suffix in TABLE_EXTS

# ---------------------- Mongo ----------------------
MD_LOGS_OK = {"done", "success", "ok", "DONE", "SUCCESS"}

def load_processed_fids(mdb) -> Set[str]:
    processed: Set[str] = set()
    colls = set(mdb.list_collection_names())
    if "preprocessing_md_logs" in colls:
        for r in mdb["preprocessing_md_logs"].find(
            {"status": {"$in": list(MD_LOGS_OK)}},
            {"fid": 1}
        ):
            fid = r.get("fid")
            if fid:
                processed.add(str(fid))
    if "sdb-tabular-result" in colls:
        for r in mdb["sdb-tabular-result"].find({}, {"fid": 1}):
            fid = r.get("fid")
            if fid:
                processed.add(str(fid))
    return processed

# 先按 v4_dataset.taxonomy 推断 subject（参考你给的处理思路），再回退到其他集合
MONGO_DATASET_META_CANDIDATES_FALLBACK = [
    "sdb-cstrverify-data",
    "sadrZh",
    "sadrEn",
    "recycle_dataset_zh",
    "recycle_dataset_en",
    "personal_dataset_en"
]

def infer_subject_from_mongo(mdb, dataset_id: str) -> str:
    colls = set(mdb.list_collection_names())

    # 1) v4_dataset 优先
    if "v4_dataset" in colls:
        doc = mdb["v4_dataset"].find_one(
            {"$or": [{"dataSetId": dataset_id}, {"datasetId": dataset_id}]},
            projection={"taxonomy": 1, "dataType": 1}
        )
        name = _subject_from_doc(doc)
        if name:
            return name

    # 2) 其他候选集合回退
    for coll in MONGO_DATASET_META_CANDIDATES_FALLBACK:
        if coll not in colls:
            continue
        doc = mdb[coll].find_one(
            {"$or": [{"dataSetId": dataset_id}, {"datasetId": dataset_id}]},
            projection={"taxonomy": 1, "dataType": 1}
        )
        name = _subject_from_doc(doc)
        if name:
            return name

    return "Unknown"

def _subject_from_doc(doc: Optional[dict]) -> Optional[str]:
    if not doc:
        return None
    tax = doc.get("taxonomy")
    # 兼容数组/字典两种
    if isinstance(tax, list) and tax:
        # 选第一条的英文/中文名
        first = tax[0]
        if isinstance(first, dict):
            nm = first.get("nameEn") or first.get("nameZh")
            if nm:
                return str(nm)
        else:
            return str(first)
    elif isinstance(tax, dict):
        nm = tax.get("nameEn") or tax.get("nameZh")
        if nm:
            return str(nm)
    # 回退 dataType
    if doc.get("dataType"):
        return str(doc["dataType"])
    return None

# ---------------------- 主流程 ----------------------
def main():
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(".", "out", f"pick_{ts}")
    ensure_dir(out_dir)

    # 读环境
    qdrant_url    = getenv("QDRANT_URL", "http://localhost:8084")
    qdrant_apikey = getenv("QDRANT_APIKEY")

    def _get_qdrant_collections(max_slots: int = 20) -> List[str]:
        cols: List[str] = []
        base = getenv("QDRANT_COLLECTION_NAME")
        if base:
            cols.append(base)
        for i in range(1, max_slots + 1):
            v = getenv(f"QDRANT_COLLECTION_NAME_{i}")
            if v:
                cols.append(v)
        # 去重且保序
        seen = set(); ordered: List[str] = []
        for name in cols:
            if name not in seen:
                ordered.append(name); seen.add(name)
        return ordered

    def _get_scan_limit() -> Optional[int]:
        lim = getenv("QDRANT_SCAN_LIMIT")
        return int(lim) if lim and lim.isdigit() else None

    collections = _get_qdrant_collections()
    if not collections:
        raise RuntimeError("No Qdrant collections configured via QDRANT_COLLECTION_NAME[_N].")
    scan_limit = _get_scan_limit()

    neo_url = getenv("N4J_URL")
    neo_user = getenv("N4J_USERNAME")
    neo_pass = getenv("N4J_PASSWORD")

    mongo_url = getenv("MONGO_URL") or getenv("MONGO_URI")
    mongo_db  = getenv("MONGO_DB") or "sdb"

    target_total_env = getenv("TARGET_TOTAL")
    target_total = int(target_total_env) if target_total_env and target_total_env.isdigit() else None

    # 客户端
    qd = QdrantClient(url=qdrant_url, api_key=qdrant_apikey)
    if not all([neo_url, neo_user, neo_pass]):
        raise RuntimeError("Missing N4J_URL / N4J_USERNAME / N4J_PASSWORD")
    neo = GraphDatabase.driver(neo_url, auth=(neo_user, neo_pass))
    if not mongo_url:
        raise RuntimeError("Missing MONGO_URL/MONGO_URI")
    mc = MongoClient(mongo_url)
    mdb = mc[mongo_db]

    print(f"[ENV] QDRANT_URL={qdrant_url}")
    print(f"[ENV] Qdrant collections: {collections} (per-col limit: {scan_limit})")

    # Step 1：Qdrant → datasetIds
    dsids: Set[str] = set()
    dsid_sources = defaultdict(set)  # datasetId -> {collection,...}

    for c in collections:
        ds_set = scroll_qdrant_datasets(qd, c, limit_per_col=scan_limit)
        dsids |= ds_set
        for ds in ds_set:
            dsid_sources[ds].add(c)

    print(f"[Qdrant] unique datasetIds: {len(dsids)}")


    # Step 2：Mongo → 已处理 fid
    processed_fids = load_processed_fids(mdb)
    print(f"[Mongo] processed_fids: {len(processed_fids)}")

    # Step 3：Neo4j → 文件统计 + 学科（subject 从 Mongo 推断）
    # dsids 是 set，先转成固定顺序列表便于分块
    dsid_list = sorted(dsids)

    # 一次性从 Mongo 批量拉 subject（优先 v4_dataset）
    subject_map = build_subject_map(mdb, dsid_list, batch_size=2000)
    print(f"[Mongo] subject_map loaded: {len(subject_map)}/{len(dsid_list)}")

    dataset_stats: List[Dict] = []
    dataset_pdf_fids: Dict[str, List[str]] = {}
    with neo.session() as sess:
        for dsid in tqdm(sorted(dsids), desc="Neo4j stats"):
            files = get_dataset_files(sess, dsid)
            if not files:
                continue
            pdfs = [fid for (fid, suf) in files if is_pdf_suffix(suf)]
            tbls = [fid for (fid, suf) in files if is_table_suffix(suf)]
            total = len(files)
            if total == 0 or len(pdfs) == 0:
                continue  # 仅保留含 PDF 的数据集

            pdf_ratio = len(pdfs) / total
            table_ratio = len(tbls) / total
            pdf_table_sum = pdf_ratio + table_ratio  # 你要的排序键

            subject = subject_map.get(dsid, "Unknown")

            dataset_stats.append({
                "datasetId": dsid,
                "subject": subject,
                "total_files": total,
                "pdf_count": len(pdfs),
                "table_count": len(tbls),
                "pdf_ratio": round(pdf_ratio, 6),
                "table_ratio": round(table_ratio, 6),
                "pdf_table_sum": round(pdf_table_sum, 6),
                "source_collections": "|".join(sorted(dsid_sources.get(dsid, []))),
            })
            dataset_pdf_fids[dsid] = pdfs

    # 按 pdf_ratio + table_ratio 降序
    dataset_stats.sort(key=lambda x: x["pdf_table_sum"], reverse=True)

    # Step 4：构建全量行 & 已处理/未处理拆分
    global_rows: List[Dict] = []
    processed_rows: List[Dict] = []
    unprocessed_rows: List[Dict] = []

    for stat in dataset_stats:
        dsid = stat["datasetId"]
        subj = stat["subject"]
        pdf_table_sum = stat["pdf_table_sum"]
        for fid in dataset_pdf_fids.get(dsid, []):
            row = {
                "fid": fid,
                "datasetId": dsid,
                "subject": subj,
                "is_processed": fid in processed_fids,
                "dataset_pdf_table_sum": pdf_table_sum,
                "dataset_pdf_ratio": stat["pdf_ratio"],
                "dataset_table_ratio": stat["table_ratio"],
                "source_collections": "|".join(sorted(dsid_sources.get(dsid, []))),
            }
            global_rows.append(row)
            (processed_rows if row["is_processed"] else unprocessed_rows).append(row)

    print(f"[Split] global={len(global_rows)}, processed={len(processed_rows)}, unprocessed={len(unprocessed_rows)}")

    # 可选：按 pdf_table_sum 选前 N 个未处理
    selected_unprocessed: List[Dict] = []
    if target_total:
        unprocessed_rows.sort(key=lambda x: x["dataset_pdf_table_sum"], reverse=True)
        selected_unprocessed = unprocessed_rows[:target_total]
        print(f"[Pick] selected_unprocessed={len(selected_unprocessed)} (TARGET_TOTAL={target_total})")

    # Step 5：落盘
    ensure_dir(out_dir)

    with open(os.path.join(out_dir, "pdf_fids_processed.jsonl"), "w", encoding="utf-8") as f:
        for r in processed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(os.path.join(out_dir, "pdf_fids_unprocessed.jsonl"), "w", encoding="utf-8") as f:
        for r in unprocessed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if selected_unprocessed:
        with open(os.path.join(out_dir, "selected_unprocessed_top.jsonl"), "w", encoding="utf-8") as f:
            for r in selected_unprocessed:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 全局文件级统计
    with open(os.path.join(out_dir, "global_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "fid", "datasetId", "subject", "is_processed",
            "dataset_pdf_table_sum", "dataset_pdf_ratio", "dataset_table_ratio",
            "source_collections"
        ])
        w.writeheader()
        for r in global_rows:
            w.writerow(r)

    # 数据集级统计
    with open(os.path.join(out_dir, "dataset_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "datasetId", "subject", "total_files", "pdf_count",
            "table_count", "pdf_ratio", "table_ratio", "pdf_table_sum",
            "source_collections"
        ])
        w.writeheader()
        for r in dataset_stats:
            w.writerow(r)

    print(f"[DONE] Outputs at: {out_dir}")

if __name__ == "__main__":
    main()

