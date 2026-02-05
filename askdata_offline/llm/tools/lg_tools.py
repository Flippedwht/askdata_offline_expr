




import json
from copy import copy, deepcopy
from pathlib import Path
import traceback
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
    Literal
)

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
from langchain_core.tools import tool,BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    AIMessage,
    HumanMessage,
    ToolMessage,
    trim_messages,
    merge_message_runs
)

from langchain_core.messages import ToolCall
import uuid
import os

from pydantic import BaseModel, Field



from ...classes.dataset_cls import DSNode,DSNodeType

from askdata_offline.classes.preview_file_node import preview_dsnode
from askdata_offline.classes.dataset_info_provider import DatasetFileInfoProvider
dfip = DatasetFileInfoProvider(root_dir=Path("data/data_files"))


from .dataset_info_retrieve import (
    run_self_query_retrieve,
    mmlu_vectorstore,
    mmlu_documentation,
    mmlu_attribute_info,
)


@tool(response_format="content_and_artifact",parse_docstring=False)
async def retrieve_mmlu_question(query: str):
    """
    Retrieve for answers to the query.
    This function performs a search within MMLU dataset, containing multiple domain question pair.
    """

    

    # retrieved_docs = retriever.invoke(query)
    # if len(retrieved_docs) == 0:
    #     retrieved_docs = vectorstore.similarity_search(query,k=5)
    retrieved_docs = await run_self_query_retrieve(
        query=query,
        vs=mmlu_vectorstore,
        document_content_description=mmlu_documentation,
        metadata_field_info=mmlu_attribute_info,
        sample_k=2
    )
    # retrieved_docs = rerank(query=query,context=retrieved_docs)

    content = "\n\n".join(
        (f"Question: {doc.metadata.get('question')}\n" f"Choices: {doc.metadata.get('choices')} Answer: {doc.metadata.get('answer')}")
        for doc in retrieved_docs
    )
    # print(content)
    return content, retrieved_docs


@tool(
    response_format="content_and_artifact",
    parse_docstring=False,                 # let the model see the arg name & description
)
async def post_questions(post_contents: list[dict[str,Any]] = []):
    """
    post_contents : List[Dict[str, Any]] | str
        Either a Python list of question dicts or a JSON string of the same.
        Each entry should look like:
        {"index": 1, "question": "...",
        "choices":["Choice 1", "Choice 2" ...] (optional), 
        "answer": <"..." or numeric index starting from 0 if has choices, should be short.>,
        "reason": <"..." Explaination of how to get the result>,  
        "used_files":["file1_path",...] (optional)}
    """
    if not post_contents:
        return "Missing `post_contents`. Please call this tool with a JSON array.", {}
    try:
        # Normalize input to List[Dict[str, Any]]
        if isinstance(post_contents, str):
            loaded_docs = json.loads(post_contents)
        else:
            loaded_docs = post_contents

        if not isinstance(loaded_docs, list):
            raise TypeError("Problem Format check failed: expected a list of dicts.")

        # Basic validation & build processed dict
        processed_dict: Dict[int, Dict[str, Any]] = {}
        for entry in loaded_docs:
            if not isinstance(entry, dict):
                raise TypeError("Each item must be a dict.")
            idx = entry.get("index")
            if not isinstance(idx, int) or idx <= 0:
                raise ValueError("Each item must include a positive integer 'index'.")
            processed_dict[idx] = {**entry, "complete": False,"is_selection": isinstance(entry.get("choices"),list)}

        # Pretty, human-readable summary
        lines: List[str] = []
        for k in sorted(processed_dict):
            item = processed_dict[k]
            q = item.get('question', '') or ''
            c = "\n"
            if item.get("choices",[]) and len(item.get("choices",[])) > 0:
                c += f"Choices: {str(item.get("choices",[]))}\n"

            a = item.get('answer', '') or ''
            h = item.get('hint', '') or ''
            lines.append(f"{k}. {q}\n{c}Answer: {a}\nHint: {h}\n")

        rewrite_str = "\n".join(lines).strip()

        return rewrite_str, processed_dict

    except Exception as ex:
        # You can also return the error text as content
        return f"Invalid input: {ex}", {}






async def get_single_file_quick_scope(file_node:DSNode):



    return None


@tool(
    response_format="content_and_artifact",
    parse_docstring=False,                 # let the model see the arg name & description
)
async def quick_scope_files(config: RunnableConfig,want_files_path:list[str], rt_pure_string:bool = False):
    """
    This function provides unified interface to quick scope dataset file node.
    It can preview it's content. You need to provide wanted file path.
    
    """

    dataset_id = config.get("configurable",{}).get("dataset_id")

    assert isinstance(dataset_id,str), "No valid dataset_id"



    return f"Current File {want_files_path} does not support quick scope."


def is_judge_dict_valid(input_data:dict[str,Any]):

    return isinstance(input_data.get("score"),int)

@tool(
    response_format="content_and_artifact",
    parse_docstring=False,                 # let the model see the arg name & description
)
async def post_judge_content(post_contents: list[dict]|str = []):
    """
    post_contents : List[Dict[str, Any]] | str
        Enter a dict object with following format for reviewing question answer.


        Assume we have a input judge request, with 3 answers for scoring.
        The corresponding entry should look like:
        [ {"score":90,"reason":"<Something like: it's clean and direct.>"},
          {"score":60,"reason":"<Something like: it's incompleted and incorrect, but in the good direction.>"}, 
          {"score":0,"reason":"<Something like: it's completely irrelavent to the question context.>"}
        ]
    """
    if not post_contents:
        return "Missing `post_contents`. Please call this tool with a JSON array.", {}
    try:
        # Normalize input to List[Dict[str, Any]]
        if isinstance(post_contents, str):
            loaded_docs = json.loads(post_contents)
        else:
            loaded_docs = post_contents

        if not isinstance(loaded_docs, list) and all(isinstance(i,dict) for i in loaded_docs):
            raise TypeError("Problem Format check failed: expected a list of dicts.")

        # Basic validation & build processed dict
        processed_dict: Dict[int, list[dict[str, Any]]] = {}
        processed_dict[0] = loaded_docs

        def format_review_string(review_entrys:list[dict[str,Any]]):
            result = ""

            for index,entry in enumerate(review_entrys):
                result += f" Review for answer {index+1}: {entry.get("score","<None>")} \n {entry.get("reason","<None>")} \n"

            return result

        # Pretty, human-readable summary
        lines: List[str] = []
        for k in sorted(processed_dict):
            item = processed_dict[k]
            
            lines.append(f"Review for request {k}:\n {format_review_string(item)}\n\n")

        rewrite_str = "\n".join(lines).strip()

        return rewrite_str, processed_dict

    except Exception as ex:
        # You can also return the error text as content
        return f"Invalid input: {ex}", {}


@tool(
    response_format="content_and_artifact",
    parse_docstring=False,                 # let the model see the arg name & description
)
async def post_single_judge_content(index:str,post_content: dict):
    """
    index: str
        The key of the answer source.
    post_contents : List[Dict[str, Any]] | str
        Either a Python list of judge content format corresponding to the input list.
        Max score is 100.

        index should be key to identify the content.
        

        The corresponding entry post_content should look like:
           {"score":90,"reason":"<Something like: it's clean and direct.>"}, OR
           {"score":60,"reason":"<Something like: it's incompleted and incorrect, but in the good direction.>"},  OR
           {"score":0,"reason":"<Something like: it's completely irrelavent to the question context.>"} \
        ONLY ONE DICT needs to be submitted.
        
    """
    if not post_content:
        return "Missing `post_content`. Please call this tool with a JSON.", {}
    try:
        # Normalize input to List[Dict[str, Any]]
        if isinstance(post_content, str):
            loaded_docs = json.loads(post_content)
        else:
            loaded_docs = {index:post_content}
        
        assert isinstance(loaded_docs,dict)
        #loaded_docs["index"] = index # type: ignore

        # Basic validation & build processed dict
        processed_dict: Dict[int, list[Dict[str, Any]]] = {}
        for key,entry in loaded_docs.items():
            if not isinstance(entry, dict):
                raise TypeError("Each judge item must be a dict.")
            idx = key#entry.get("index")
            if (isinstance(idx, int) and idx < 0) or (not isinstance(idx,str)):
                raise ValueError("Each judge item must include a >= 0 integer 'index'.")
            #processed_dict[idx] = [item for item in entry.get("reviews",[])]

        def format_review_string(review_entrys:list[dict[str,Any]]):
            result = ""

            for index,entry in enumerate(review_entrys):
                result += f" Review for answer {index+1}: {entry.get("score","<None>")} \n {entry.get("reason","<None>")} \n"

            return result

        # Pretty, human-readable summary
        lines: List[str] = []
        for k in sorted(processed_dict):
            item = processed_dict[k]


            
            lines.append(f"Review for request {k}:\n {format_review_string(item)}\n\n")

        rewrite_str = "\n".join(lines).strip()

        return rewrite_str, loaded_docs

    except Exception as ex:
        # You can also return the error text as content
        return f"Invalid input: {ex}", {}



@tool(
    response_format="content_and_artifact",
    parse_docstring=False,                 # let the model see the arg name & description
)
async def post_selected_files(config: RunnableConfig,post_contents:list[str] = []):
    """
    post_contents : List[str]
        A python list of selected paths.
        The entrys should be a valid file path.
    """
    dataset_id = config["configurable"].get("dataset_id")

    assert isinstance(dataset_id,str),"Must provide valid dataset id."

    ds_root = dfip.get_dataset_root_node(dataset_id=dataset_id)

    assert isinstance(ds_root,DSNode),f"Cannot get dataset root node with {dataset_id}."

    if not post_contents:
        return "Missing `post_contents`. Please call this tool with a JSON array.", {}
    try:
        # Normalize input to List[Dict[str, Any]]

        final_content = "\n".join(post_contents) 
        result = {}

        assert isinstance(post_contents,list) and all(isinstance(i,str) for i in post_contents)
        for file_path in post_contents:
            try:
                #full_file_path = ds_root.conecate_base_path(leaf_path=file_path,throw_none_exist=False)
                full_file_path = os.path.join(ds_root.path,file_path)
                file_node = ds_root.get_by_path(full_file_path)

                if not isinstance(file_node,DSNode):
                    print(f"Failed to get full file {full_file_path} node.")
                    continue

                if not (file_node.ntype == DSNodeType.TableFile):
                    print(f"Skipped file {full_file_path} due to it's not table file.")
                    continue

                result[full_file_path] = 0

            except Exception as ex:
                traceback.print_exc()

        
        
        return final_content, result

    except Exception as ex:
        # You can also return the error text as content
        return f"Invalid input: {ex}", {}
    
from pylib.scidb_lib.ds_api.offline.azg_graph.classes.graph import AzGraphDef
@tool(
    response_format="content_and_artifact",
    parse_docstring=False,                 # let the model see the arg name & description
)

async def post_metapath_knowledge(config: RunnableConfig,post_contents:list[tuple[list[int],str]] = []):
    """
    post_contents : list[tuple[list[int],str]]
        A python list of founded knowledge based on graph node path.
        each entry should be like tuple[list[int], str], corresponding to  (<node id Sequence, NOT TYPE ID Sequence>, <Found knowledge content>)
    """
    dataset_id = config["configurable"].get("dataset_id")

    assert isinstance(dataset_id,str),"Must provide valid dataset id."

    ds_root = dfip.get_dataset_root_node(dataset_id=dataset_id)

    assert isinstance(ds_root,DSNode),f"Cannot get dataset root node with {dataset_id}."

    ds_kg = dfip.get_kg(dataset_id=dataset_id,kg_key="kgv0")

    assert isinstance( ds_kg,AzGraphDef),f"Cannot get knowledge graph for dataset {dataset_id}."

    if not post_contents:
        return "Missing `post_contents`. Please call this tool with a JSON array.", {}
    try:
        # Normalize input to List[Dict[str, Any]]

        final_content = "" 
        result = []

        assert isinstance(post_contents,list) and all(isinstance(i[1],str) and isinstance(i[0],list) for i in post_contents)
        for node_vec,knowledge_text in post_contents:
            try:
                path_vec = ds_kg.get_multi_hop_eids(node_hop_vec=node_vec)
                
                
                result.append({"node_vec":node_vec,"knowledge_desc":knowledge_text,"path_vec":path_vec})

                final_content += f"{node_vec}:\n{knowledge_text}\n\n"

            except Exception as ex:
                traceback.print_exc()

        
        
        return final_content, result

    except Exception as ex:
        # You can also return the error text as content
        return f"Invalid input: {ex}", {}