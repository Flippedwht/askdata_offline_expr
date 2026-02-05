from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Optional

import aiosqlite

from ..classes.judge_result_parser import SingleAskedQuestion

from pylib.langgraph_utils.llm_provider import LLMProvider

from ..classes.dataset_cls import DSNode
from ..classes.dataset_info_provider import DatasetFileInfoProvider


from pylib.langgraph_utils.prompt import PromptTemplateWrap

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_core.runnables import RunnableConfig

from langgraph.pregel.types import StateSnapshot
from langgraph.graph import MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    AIMessage,
    HumanMessage,
    ToolMessage,
    trim_messages,
    merge_message_runs,
)
from pylib.langgraph_utils.langgraph_utils import LangGraphUtils, LLMProvider
from pylib.langgraph_utils.checkpointer_utils import CheckpointerUtils

from langchain_openai import ChatOpenAI
from langchain_community.chat_models.tongyi import ChatTongyi

llmp = LLMProvider(
    default_llm=ChatOpenAI(
        model="qwen-plus",
        api_key=os.getenv("ALI_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        streaming=True,
        stream_usage=True,  # Enable stream mode by default
        # extra_body={
        #     "enable_thinking": True,
        #     "incremental_output": True  # 必须加，才能启用思考模式
        # }
    )
)

llmp_thinking = LLMProvider(
    default_llm=ChatTongyi(
        # 您可按需更换为其它深度思考模型
        model="qwen-plus",
        api_key=os.getenv("ALI_API_KEY"),
        openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        streaming=True,
        stream_usage=True,
        model_kwargs={"enable_thinking": True},
    )
)


def get_prompt_template(config: RunnableConfig, prompt_key: str):
    if not isinstance(
        config["configurable"].get("PromptDict"), dict
    ):  # pyright: ignore[reportTypedDictNotRequiredAccess]
        raise ValueError(f"Cannot find PromptDict in running configs.")

    prompt_dict = config["configurable"].get(
        "PromptDict"
    )  # pyright: ignore[reportTypedDictNotRequiredAccess]

    if not isinstance(prompt_dict.get(prompt_key), PromptTemplateWrap):
        raise ValueError(f"Cannot find {prompt_key} within prompt dict.")

    return prompt_dict.get(prompt_key)


def get_debug_level(config: RunnableConfig) -> int:
    if not isinstance(config["configurable"].get("debug_level"), int): # type: ignore
        return 0

    debug_level = config["configurable"].get("debug_level") # type: ignore

    return int(debug_level)


from askdata_offline.classes.preview_file_node import MetaInfoPreProcess,preview_dsnode

dsfip = DatasetFileInfoProvider(root_dir=Path("data/data_files"))


async def get_ds_related_info(dataset_id:str, allow_preview:bool = True):
    dataset_metadata = dsfip.get_dataset_metadata(dataset_id)

    assert isinstance(dataset_metadata, dict)

    dataset_rootnode = dsfip.get_dataset_root_node(dataset_id=dataset_id)

    assert isinstance(dataset_rootnode, DSNode)

    dataset_structure_info = await dataset_rootnode.generate_slim_dict(
            trim_prefix=dataset_rootnode.path,
            preview_func=preview_dsnode if allow_preview else None,
        )
    
    return dataset_metadata,dataset_rootnode,dataset_structure_info


async def format_user_provide_ds_info(dataset_id: str, template: PromptTemplateWrap):

    dataset_metadata,dataset_rootnode,dataset_structure_info = await get_ds_related_info(dataset_id=dataset_id)

    query_str = template.format(
        dataset_title=dataset_metadata["title"],
        dataset_desc=dataset_metadata["introduction"],
        dataset_structure=dataset_structure_info
    )

    return query_str

async def format_user_provide_ds_info_wo_preview(dataset_id: str, template: PromptTemplateWrap):

    dataset_metadata,dataset_rootnode,dataset_structure_info = await get_ds_related_info(dataset_id=dataset_id,allow_preview=False)

    query_str = template.format(
        dataset_title=dataset_metadata["title"],
        dataset_desc=dataset_metadata["introduction"],
        dataset_structure=dataset_structure_info
    )

    return query_str


from pylib.scidb_lib.ds_api.offline.azg_graph.classes.graph import AzGraphDef

async def format_user_provide_ds_info_w_kg(dataset_id: str, template: PromptTemplateWrap, kg_version_key:str = "kgv0"):

    dataset_metadata,dataset_rootnode,dataset_structure_info = await get_ds_related_info(dataset_id=dataset_id)

    kg_obj = dsfip.get_kg(dataset_id=dataset_id,kg_key=kg_version_key)

    assert isinstance(kg_obj,AzGraphDef)

    query_str = template.format(
        dataset_title=dataset_metadata["title"],
        dataset_desc=dataset_metadata["introduction"],
        dataset_structure=dataset_structure_info,
        kg_desc = kg_obj.get_simple_kg_format_dict()
    )

    return query_str





eval_data_payload_type = list[dict[str,str|list[str]]]


def evaluation_eval_data_payload_type(payload:eval_data_payload_type):

    def eval_entry(answer_entry:dict):
        if not isinstance(answer_entry.get("question"),str):
            return False
        
        if not isinstance(answer_entry.get("answers"),list):
            return False
        
        if not len(answer_entry["answers"])>0:
            return False

        return True
    
    for entry in payload:
        if not eval_entry(entry):
            print(f"Invalid entry.")
            return False
    return True

def format_question_evaluation_str(payload: eval_data_payload_type) -> str:
    """
    Convert evaluation payload into a formatted string
    suitable for prompting an LLM judge.
    """
    assert evaluation_eval_data_payload_type(payload=payload)

    result_lines = []

    for i, entry in enumerate(payload):
        question = entry.get("question", "").strip()
        answers = entry.get("answers", [])

        result_lines.append(f"<question {i}> {question}")

        if isinstance(entry.get("reference_answer"),str):
            result_lines.append(f"<reference_answer> {entry.get("reference_answer")} </reference_answer>")

        for j, ans in enumerate(answers):
            ans_str = str(ans).strip()
            result_lines.append(f"<answer {j}> {ans_str}</answer {j}>")

        result_lines.append(f"</question {i}>")  # add blank line between questions

    return "\n".join(result_lines).strip()

def format_qa_evaluation_str2(saq:SingleAskedQuestion):
    """
    Convert evaluation payload into a formatted string
    suitable for prompting an LLM judge.
    Does not support multi question at a time.
    """
    assert isinstance(saq,SingleAskedQuestion)

    result_lines = []

    entry = saq
    question = entry.question.strip()
    answers = entry.answers

    result_lines.append(f"<question 0> {question}")

    if isinstance(entry.reference_answer,str):
        result_lines.append(f"<reference_answer> {entry.reference_answer} </reference_answer>")

    want_eval_ans_keys = sorted(key for key,item in answers.items() if item.evaluation is None and item.valid)

    provided_eval_ans_keys = sorted(key for key,item in answers.items() if item.evaluation is not None)

    if len(provided_eval_ans_keys) > 0:
        for j, ans_key in enumerate(provided_eval_ans_keys):
            
            ans = answers[ans_key]
            assert ans.evaluation is not None
            
            ans_str = str(ans.answer_content).strip()
            result_lines.append(f"<reference juedgement {j}>")
            result_lines.append(f"<answer> {ans_str}</answer>")
            result_lines.append(f"<score>{ans.evaluation.score}</score>")
            result_lines.append(f"<reason>{ans.evaluation.reason}</reason>")
            result_lines.append(f"</reference juedgement {j}>")

            result_lines.append("")

    for j, ans_key in enumerate(want_eval_ans_keys):
        ans = answers[ans_key]
        ans_str = str(ans.answer_content).strip()
        result_lines.append(f"<answer {j}> {ans_str}</answer {j}>")

        result_lines.append("")

    result_lines.append(f"</question 0>")  # add blank line between questions

    return "\n".join(result_lines).strip()

async def format_user_judge_request(dataset_id: str,payload: SingleAskedQuestion, template: PromptTemplateWrap):

    dataset_metadata,dataset_rootnode,dataset_structure_info = await get_ds_related_info(dataset_id=dataset_id,allow_preview=True)



    question_evaluation_text=format_qa_evaluation_str2(saq=payload)

    query_str = template.format(
        dataset_title=dataset_metadata["title"],
        dataset_desc=dataset_metadata["introduction"],
        dataset_structure=dataset_structure_info,

        question_evaluation_text=question_evaluation_text
    )

    return query_str

