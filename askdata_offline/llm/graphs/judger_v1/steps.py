import json
from copy import copy, deepcopy
from typing import Any, Union, Literal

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
from langchain_core.tools import tool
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

from pylib.langgraph_utils.state_operate import ForceSetListContent

from ....classes.judge_result_parser import SingleAskedQuestion
from pylib.langgraph_utils.llm_provider import LLMProvider

from ...action_rt_cls import GraphRuntimeConfig

from ...shared import format_user_judge_request, get_debug_level, get_prompt_template

from pylib.langgraph_utils.prompt import PromptTemplateWrap
from pylib.langgraph_utils.langgraph_utils  import LangGraphUtils


import inspect
from ...tools.lg_tools import post_judge_content, post_single_judge_content

from .state import JudgerV1LGState


def get_evaluated_data_dict_from_state(rt_config: GraphRuntimeConfig):

    collected_tool_messages: list[ToolMessage] = rt_config.filter_history_msg(
        select_func=lambda msg: msg.type == "tool"
        and getattr(msg,"name",None) in ("post_single_judge_content",)  # type: ignore
    )

    # completed_judge_querys = {
    #     msg.artifact.get("index", "<Unknown>"): msg.artifact
    #     for msg in collected_tool_messages
    # }\
    completed_judge_querys={}

    for msg in collected_tool_messages:
        artifact = msg.artifact

        if len(artifact) ==1:
            key = list(artifact.keys())[0]

            if key in completed_judge_querys:
                print(f"Warning! Duplicate completed judge query for {key}")
            else:

                completed_judge_querys[key] = artifact[key]
        
        elif len(artifact) ==0:
            pass
        else:
            print(f"Unexpected artifact length for single judge only.")

    return completed_judge_querys


def get_current_qst_object(rt_config: GraphRuntimeConfig):
    human_last = rt_config.select_last_msg(allow_types=("human",), trim_to=1)[-1]
    assert isinstance(human_last, HumanMessage)

    assert isinstance(
        human_last.additional_kwargs.get("raw_qst_content"), dict
    ), "Must have valid raw input payload data in first human input message."

    qst_obj = SingleAskedQuestion.from_dict(data_dict=human_last.additional_kwargs.get("raw_qst_content"))  # type: ignore

    assert len(qst_obj.answers) > 0, "No valid answers were found."

    return qst_obj


def get_next_qst_evaluate_key_list(rt_config: GraphRuntimeConfig):

    qst_obj = get_current_qst_object(rt_config=rt_config)
    completed_judge_data = get_evaluated_data_dict_from_state(rt_config=rt_config)

    qst_obj_keys = sorted(list(qst_obj.answers))

    completed_judge_keys = sorted(list(completed_judge_data.keys()))

    return [i for i in qst_obj_keys if i not in completed_judge_keys]


# Step 1: Search related question within mmlu library
async def judge_answers(state: MessagesState, config: RunnableConfig):
    """Generate tool call for retrieval or respond."""

    func_name = inspect.currentframe().f_code.co_name

    rt_config = GraphRuntimeConfig(state=state, config=config, current_node=func_name)
    debug_level = rt_config.debug_level

    llmp = rt_config.get_llmp()
    system_prompt = rt_config.get_prompt_template(f"{func_name}.system")
    assert isinstance(system_prompt, PromptTemplateWrap)
    assert isinstance(llmp, LLMProvider)

    system_message_content = system_prompt.format()

    system_msg = SystemMessage(system_message_content)

    # Trim to last human message
    human_last = rt_config.select_last_msg(allow_types=("human",), trim_to=1)[-1]

    messages = [system_msg, human_last]

    if debug_level >= 2:
        print(func_name, messages)
    # llm_with_tools = load_chat_model().bind_tools([retrieve])
    rt_config.increment_round()

    llm = llmp[func_name]
    llm_with_tools = llm.bind_tools(
        [post_judge_content], tool_choice="post_judge_content"
    )
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


async def judge_v1_entrypoint(state: JudgerV1LGState, config: RunnableConfig):
    """init_state and preflight check."""

    func_name = inspect.currentframe().f_code.co_name

    rt_config = GraphRuntimeConfig(state=state, config=config, current_node=func_name)
    debug_level = rt_config.debug_level

    llmp = rt_config.get_llmp()
    assert isinstance(llmp, LLMProvider)

    human_last = rt_config.select_last_msg(allow_types=("human",), trim_to=1)[-1]
    assert isinstance(human_last, HumanMessage)

    assert isinstance(
        human_last.additional_kwargs.get("raw_qst_content"), dict
    ), "Must have valid raw input payload data in first human input message."

    qst_obj = SingleAskedQuestion.from_dict(data_dict=human_last.additional_kwargs.get("raw_qst_content"))  # type: ignore

    assert len(qst_obj.answers) > 0, "No valid answers were found."

    next_lg_node = "evaluation_router"

    return {
        "worked_lg_nodes": ForceSetListContent(data=[func_name]),
        "next_lg_node": next_lg_node,
        "counter": state.get("counter",0) + 1,
    }


async def evaluation_router(state: JudgerV1LGState, config: RunnableConfig):

    func_name = inspect.currentframe().f_code.co_name

    rt_config = GraphRuntimeConfig(state=state, config=config, current_node=func_name)

    eval_key_list = get_next_qst_evaluate_key_list(rt_config=rt_config)

    if len(eval_key_list) == 0:
        next_lg_node = "__END__"

        tool_last = rt_config.select_last_msg(allow_types=("tool",), trim_to=1)[-1] 


        if not (isinstance(tool_last, ToolMessage) and getattr(tool_last,"name",None) in ("post_judge_content",)):
            qst_obj = get_current_qst_object(rt_config=rt_config)
            completed_judge_data = get_evaluated_data_dict_from_state(rt_config=rt_config)

            sorted_keys = sorted(list(qst_obj.answers.keys()))

            extracted_results = []
            for index,key in enumerate(sorted_keys):
                assert key in completed_judge_data
                input_data = deepcopy(completed_judge_data.get(key,{}))
                input_data["index"] = index
                extracted_results.append(input_data)
        

            artifact = {0:extracted_results}

            new_tool_message = LangGraphUtils.quick_gen_tool_msg(
                tool_name="post_judge_content",
                tool_artifact=artifact,
                tool_content=json.dumps(artifact,ensure_ascii=False,indent=2),
                tool_node="post_judge_content"
            )
            return {
                "messages":[new_tool_message],
                "worked_lg_nodes": [func_name],
                "next_lg_node": next_lg_node,
                "counter": state["counter"] + 1,
            }



        
    else:
        next_lg_node = "judge_single_answer"
        


    return {
        "worked_lg_nodes": [func_name],
        "next_lg_node": next_lg_node,
        "counter": state["counter"] + 1,
    }


async def judge_single_answer(state: JudgerV1LGState, config: RunnableConfig):
    """Generate tool call for retrieval or respond."""

    func_name = inspect.currentframe().f_code.co_name

    rt_config = GraphRuntimeConfig(state=state, config=config, current_node=func_name)
    debug_level = rt_config.debug_level

    system_prompt = rt_config.get_prompt_template(f"{func_name}.system")
    assert isinstance(system_prompt, PromptTemplateWrap)
    system_message_content = system_prompt.format()

    system_msg = SystemMessage(system_message_content)

    eval_key_list = get_next_qst_evaluate_key_list(rt_config=rt_config)
    eval_key = eval_key_list[0]
    qst_obj = get_current_qst_object(rt_config=rt_config)

    ans_obj = qst_obj.answers[eval_key]

    qst_obj.answers = {eval_key:ans_obj}

    user_req_text = await format_user_judge_request(
                dataset_id=qst_obj.src_dataset_id,
                template=rt_config.get_prompt_template(f"judge_answers.user"),
                payload=qst_obj,
            )

    # Trim to last human message
    human_last = HumanMessage(content=user_req_text)#rt_config.select_last_msg(allow_types=("human",), trim_to=1)[-1]
    messages = [system_msg, human_last]


    if debug_level >= 2:
        print(func_name, messages)
    # llm_with_tools = load_chat_model().bind_tools([retrieve])
    rt_config.increment_round()

    llm = rt_config.get_llm_for_node(node_name=func_name)
    llm_with_tools = llm.bind_tools(
        [post_single_judge_content], tool_choice="post_single_judge_content"
    )
    # 1) LLM produces tool call(s)
    ai_msg = await llm_with_tools.ainvoke(messages)

    # 2) Execute tool call(s) inline
    tool_messages: list[ToolMessage] = []
    tool_calls = getattr(ai_msg, "tool_calls", None) or []

    assert len(tool_calls) == 1
    for tc in tool_calls:
        # LangChain tool_call shape typically: {"name": ..., "args": ..., "id": ...}
        tool_name = tc.get("name")
        #tool_args = tc.get("args", {}) or {}

        if tool_name != post_single_judge_content.name:
            result = ToolMessage(
                content=json.dumps({"error": f"Unexpected tool: {tool_name}"},ensure_ascii=False)
            )
        else:
            tc["args"]["index"] = eval_key
            result = await post_single_judge_content.ainvoke(tc)

        # ToolMessage content should be string (json-encoded is typical)
        tool_messages.append(
            result
        )

    # 3) Append tool result(s) to the conversation
    #messages_after_tool = messages + [ai_msg] + tool_messages

    # 4) Optional: have the model produce a final “normal” AI message after tool output
    #final_llm = rt_config.get_llm_for_node(node_name=func_name)
    #final_msg = await final_llm.ainvoke(messages_after_tool)

    return {
        "messages": [ai_msg, *tool_messages],
        "worked_lg_nodes": [func_name],
        "next_lg_node": "evaluation_router",
        "counter": state.get("counter", 0) + 1,
    }
