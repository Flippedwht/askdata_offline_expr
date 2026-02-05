import json
from copy import copy, deepcopy
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union, Literal

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    ToolCall,
    ToolMessage,
    convert_to_messages,
)
from langgraph.graph import MessagesState
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool, BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    AIMessage,
    HumanMessage,
    ToolMessage,
    trim_messages,
    merge_message_runs,
)

from langchain_core.messages import ToolCall
import uuid
import os

from pydantic import BaseModel, Field

from pathlib import Path

import json
from pathlib import Path
from typing import Any

from pylib.scidb_lib.ds_api.offline.azg_graph.classes import AzGraphDef,AzGEdge,AzGNode,AzGraphDictionaryStore  # adjust import path if needed

from ...classes.scidb_kg_graph_def import NodeType,EdgeType,EdgeTypeValidateDict


from ..action_rt_cls import GraphRuntimeConfig




graph_store = AzGraphDictionaryStore(store_dir=Path("data/graph_store"))

@tool(
    response_format="content_and_artifact",
    parse_docstring=False,
)
async def update_graph_defs(
    config: RunnableConfig,
    node_defs: list[tuple[str, str]] = [],
    edge_defs: list[tuple[tuple[str, str], str, tuple[str, str]]] = [],
    remove_node: list[tuple[str, str]] = [],
    remove_edge: list[tuple[tuple[str, str], str, tuple[str, str]]] = [],
):
    """
    Prepare a normalized, validated simple knowledge graph.

    Inputs
    ------
    node_defs:
        Nodes to ADD as (node_type, node_name).

        Any node name should be all small cases

        Prepare a normalized, validated simple knowledge graph.

        Inputs
        ------
        node_defs:
            Nodes to ADD as (node_type, node_name).

            For COLLECTION:
                Use a short, lowercase-preferred, descriptive label that summarizes the type of data the collection contains.
                Derive this name from the table headers or the file name to best reflect the dataset’s content.

            For PROPERTY:
                Use the table column name. Try to connect PROPERTY to CONCEPT and PROPERTY to complete semantic infomation.

            For FILE:
                Use the full exact file path it refers to (for example, '/V1/data.xlsx').

            For CONCEPT:
                Use a single lowercase-preferred word or as few words as possible.
                Prefer one concept per semantic type (reuse existing ones such as “city”, “year”, etc.).
                Do not create composite concepts; use multiple concept nodes and connect them to same source instead.

            For INSTANCE:
                Use a single lowercase-preferred word or as few words as possible, directly referencing a real-world entity.
                Do not use concept-level terms like “cities” or “location”.

        node_type ∈ {"COLLECTION","FILE","CONCEPT","INSTANCE","PROPERTY"}.

    edge_defs:
        Edges to ADD as ((src_node_type, src_name), edge_type, (dst_node_type, dst_name)).
        edge_type ∈ {"HAS_PROPERTY","OF_CONCEPT","HAS_INSTANCE","INCLUDES_FILE","FROM_FILE","QUALIFIES"}.
        Valid Edge pairs types should be one of the following:
            | Edge Type       | From       | To       | Meaning                       |
            | --------------- | ---------- | -------- | ----------------------------- |
            | `HAS_PROPERTY`  | Collection | Property | Declares a column/field       |
            | `INCLUDES_FILE` | Collection | File     | Links dataset to source files |
            | `OF_CONCEPT`    | Property   | Concept  | Semantic type                 |
            | `HAS_INSTANCE`  | Property   | Instance | Assigned value                |
            | `QUALIFIES`     | Property   | Property | Qualifier chain               |
            | `NARROWER_THAN` | Concept    | Concept  | Taxonomy                      |
            | `MEMBER_OF`     | Instance   | Concept  | Global typing                 |



    remove_node:
        Nodes to REMOVE as (node_type, node_name).

    remove_edge:
        Edges to REMOVE as ((src_node_type, src_name), edge_type, (dst_node_type, dst_name)).

    Output
    ------
    content:
        Human-readable summary of intended changes and any issues detected.
    """

    dataset_id = config["configurable"].get("dataset_id") # type: ignore

    assert isinstance(dataset_id,str),"Must provide valid dataset id."

    graph_key = f"aigg-{dataset_id}"

    graph: AzGraphDef = graph_store.get_graph(name=graph_key) # type: ignore

    if graph is None:
        graph = AzGraphDef(
            name=graph_key,
            node_type_map=NodeType,
            edge_type_map=EdgeType,
            valid_edge_type_set=EdgeTypeValidateDict
        )

    # --- helpers & reverse maps ---
    node_type_name_to_int = {v: k for k, v in graph.node_type_map.items()}
    edge_type_name_to_int = {v: k for k, v in graph.edge_type_map.items()}

    errors: list[str] = []
    warnings: list[str] = []
    actions: list[dict] = []

    def _index_nodes():
        idx: dict[tuple[int, str], list[int]] = {}
        for nid, n in graph.nodes.items():
            idx.setdefault((n.node_type, n.name), []).append(nid)
        return idx

    def _resolve_node_ids(label: str, nt_name: str, name: str) -> list[int]:
        nt = node_type_name_to_int.get(nt_name)
        if nt is None:
            errors.append(f"{label}: unknown node_type '{nt_name}' for name '{name}'.")
            return []
        ids = by_type_name.get((nt, name), [])
        if not ids:
            errors.append(f"{label}: no node found for ({nt_name}, '{name}').")
            return []
        return ids

    def _expect_single_id(label: str, nt_name: str, name: str) -> int | None:
        ids = _resolve_node_ids(label, nt_name, name)
        if not ids:
            return None
        if len(ids) > 1:
            errors.append(f"{label}: ambiguous node ({nt_name}, '{name}') -> ids {ids}.")
            return None
        return ids[0]

    # Keep a fresh index as we mutate
    by_type_name = _index_nodes()

    # ---------- 1) Remove edges ----------
    removed_edges = 0
    for (src_ref, et_name, dst_ref) in remove_edge or []:
        s_nt, s_name = src_ref
        d_nt, d_name = dst_ref
        et = edge_type_name_to_int.get(et_name)
        if et is None:
            errors.append(f"remove_edge: unknown edge_type '{et_name}' for {src_ref} -> {dst_ref}.")
            continue

        s_ids = _resolve_node_ids("remove_edge.src", s_nt, s_name)
        d_ids = _resolve_node_ids("remove_edge.dst", d_nt, d_name)
        if not s_ids or not d_ids:
            continue

        # Remove all matching edge instances (cartesian pairs)
        for s_id in s_ids:
            for d_id in d_ids:
                key = (s_id, et, d_id)  # IMPORTANT: (src_nid, edge_type, dst_nid)
                if key in graph.edges:
                    await graph.delete_edge_by_index(key)
                    removed_edges += 1
                    actions.append({
                        "op": "remove_edge",
                        "edge_type": et_name,
                        "src": {"node_type": s_nt, "name": s_name, "id": s_id},
                        "dst": {"node_type": d_nt, "name": d_name, "id": d_id},
                        "edge_key": key,
                    })
                else:
                    warnings.append(f"remove_edge: edge not found {key} for {src_ref} -[{et_name}]-> {dst_ref}.")

    # ---------- 2) Remove nodes ----------
    removed_nodes = 0
    for (nt_name, name) in remove_node or []:
        nt = node_type_name_to_int.get(nt_name)
        if nt is None:
            errors.append(f"remove_node: unknown node_type '{nt_name}' for '{name}'.")
            continue
        ids = by_type_name.get((nt, name), [])
        if not ids:
            warnings.append(f"remove_node: no node found for ({nt_name}, '{name}').")
            continue

        # Delete all matches (deterministic order)
        for nid in sorted(ids):
            ok = await graph.delete_node_by_index(nid, remove_incident_edges=True)
            if ok:
                removed_nodes += 1
                actions.append({
                    "op": "remove_node",
                    "node_type": nt_name,
                    "name": name,
                    "node_id": nid,
                    "incident_edges_removed": True,
                })
            else:
                warnings.append(f"remove_node: failed to delete node_id={nid} ({nt_name}, '{name}').")

        # refresh index after deletions
        by_type_name = _index_nodes()

    # ---------- 3) Add nodes ----------
    added_nodes = 0
    created_ids: dict[tuple[int, str], int] = {}
    for (nt_name, name) in node_defs or []:
        nt = node_type_name_to_int.get(nt_name)
        if nt is None:
            errors.append(f"add_node: unknown node_type '{nt_name}' for '{name}'.")
            continue

        # If a node with same (type,name) already exists, warn and skip by default
        existing = by_type_name.get((nt, name), [])
        if existing:
            warnings.append(f"add_node: ({nt_name}, '{name}') already exists with ids {existing}; skipping new node.")
            actions.append({
                "op": "add_node",
                "node_type": nt_name,
                "name": name,
                "skipped": True,
                "existing_ids": sorted(existing),
            })
            continue

        nid = graph.next_node_id
        node = AzGNode(graph_name=graph.name, node_id=nid, node_type=nt, name=name)
        await graph.add_node(node)
        added_nodes += 1
        created_ids[(nt, name)] = nid
        by_type_name.setdefault((nt, name), []).append(nid)
        actions.append({
            "op": "add_node",
            "node_type": nt_name,
            "name": name,
            "node_id": nid,
        })

    # ---------- 4) Add edges ----------
    added_edges = 0
    for (src_ref, et_name, dst_ref) in edge_defs or []:
        s_nt_name, s_name = src_ref
        d_nt_name, d_name = dst_ref

        et = edge_type_name_to_int.get(et_name)
        if et is None:
            errors.append(f"add_edge: unknown edge_type '{et_name}' for {src_ref} -> {dst_ref}.")
            continue

        # Resolve source
        s_nt = node_type_name_to_int.get(s_nt_name)
        if s_nt is None:
            errors.append(f"add_edge.src: unknown node_type '{s_nt_name}' for '{s_name}'.")
            continue
        s_ids = by_type_name.get((s_nt, s_name), [])
        if not s_ids:
            # If the source was just created earlier in this call, we can resolve it
            nid = created_ids.get((s_nt, s_name))
            if nid:
                s_ids = [nid]
            else:
                errors.append(f"add_edge: src not found ({s_nt_name}, '{s_name}').")
                continue
        if len(s_ids) != 1:
            errors.append(f"add_edge: ambiguous src ({s_nt_name}, '{s_name}') -> ids {s_ids}.")
            continue

        # Resolve dest
        d_nt = node_type_name_to_int.get(d_nt_name)
        if d_nt is None:
            errors.append(f"add_edge.dst: unknown node_type '{d_nt_name}' for '{d_name}'.")
            continue
        d_ids = by_type_name.get((d_nt, d_name), [])
        if not d_ids:
            nid = created_ids.get((d_nt, d_name))
            if nid:
                d_ids = [nid]
            else:
                errors.append(f"add_edge: dst not found ({d_nt_name}, '{d_name}').")
                continue
        if len(d_ids) != 1:
            errors.append(f"add_edge: ambiguous dst ({d_nt_name}, '{d_name}') -> ids {d_ids}.")
            continue

        src_nid, dst_nid = s_ids[0], d_ids[0]
        key = (src_nid, et, dst_nid)  # IMPORTANT: (src_nid, edge_type, dst_nid)
        if key in graph.edges:
            warnings.append(f"add_edge: edge already exists {key}; skipping.")
            actions.append({
                "op": "add_edge",
                "edge_type": et_name,
                "src": {"node_type": s_nt_name, "name": s_name, "id": src_nid},
                "dst": {"node_type": d_nt_name, "name": d_name, "id": dst_nid},
                "edge_key": key,
                "skipped": True,
            })
            continue

        e = AzGEdge(graph_name=graph.name, edge_type=et, src_nid=src_nid, dst_nid=dst_nid)
        await graph.add_edge(e)
        added_edges += 1
        actions.append({
            "op": "add_edge",
            "edge_type": et_name,
            "src": {"node_type": s_nt_name, "name": s_name, "id": src_nid},
            "dst": {"node_type": d_nt_name, "name": d_name, "id": dst_nid},
            "edge_key": key,
        })

    # ---------- summary ----------
    parts = []
    if removed_edges: parts.append(f"removed {removed_edges} edge(s)")
    if removed_nodes: parts.append(f"removed {removed_nodes} node(s)")
    if added_nodes:   parts.append(f"added {added_nodes} node(s)")
    if added_edges:   parts.append(f"added {added_edges} edge(s)")
    if not parts:     parts.append("no net changes")

    content = "Applied: " + ", ".join(parts) + "."
    if errors:
        content += f" {len(errors)} error(s) encountered."
    elif warnings:
        content += f" {len(warnings)} warning(s)."

    artifact = {
        "graph": graph.name,
        "enums": {
            "node_type_map": graph.node_type_map,
            "edge_type_map": graph.edge_type_map,
        },
        "changes": {
            "removed_edges": removed_edges,
            "removed_nodes": removed_nodes,
            "added_nodes": added_nodes,
            "added_edges": added_edges,
        },
        "actions": actions,
        "validation": {
            "errors": errors,
            "warnings": warnings,
        },
    }

    graph_store.set_graph(graph=graph,save=True)

    return content, artifact

