import json
from copy import copy, deepcopy
from typing import (
    Any,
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
    merge_message_runs
)

from langchain_core.messages import ToolCall
import uuid
import os

from ....classes.preview_file_node import preview_dsnode_with_table_preview

from ....classes.dataset_cls import DSNode

from pylib.langgraph_utils.llm_provider import LLMProvider
from pylib.langgraph_utils.langgraph_utils import LangGraphUtils

from ...action_rt_cls import GraphRuntimeConfig

from ...shared import get_debug_level, get_prompt_template

from pylib.langgraph_utils.prompt import PromptTemplateWrap


import inspect

from ...tools.lg_tools import post_selected_files,dfip
from ...tools.graph_tools import update_graph_defs


def get_file_status_dict_from_state(state: MessagesState) -> dict[str,int] | None:
    if "file_complete_status" in state:
        return state.get("file_complete_status")
    all_messages = state["messages"]
    tool_messages = LangGraphUtils.filter_messages(messages=all_messages, filter_func=lambda msg:msg.type == "tool" and msg.name == "post_selected_files")

    if len(tool_messages) == 0:
        print(f"No valid table file post list detected, skipping.")
        return {}
    elif len(tool_messages) == 1:
        assert isinstance(tool_messages[-1],ToolMessage)
        return tool_messages[-1].artifact
    else:
        print(f"Multiple wanted post_selected_files found {len(tool_messages)}")
        return tool_messages[-1].artifact


def get_next_want_process_files_from_status(file_status_dict: dict[str, int]):
    # Filter keys whose value is 0
    zero_value_keys = [k for k, v in file_status_dict.items() if v == 0]
    
    # Sort them
    zero_value_keys.sort()
    
    return zero_value_keys

def route_next_step(state: MessagesState,config: RunnableConfig
) -> str:
    # recent_ai_messages = [msg for msg in state["messages"] if msg.type == "ai" ]
    # ai_message = recent_ai_messages[-1]
    # if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:

    #     return "tools"
    # else:
    #     return "generate"


    file_complete_status = get_file_status_dict_from_state(state=state)
    if not isinstance(file_complete_status,dict):
        return "ProcessFile"
    if len(get_next_want_process_files_from_status(file_status_dict=file_complete_status)) == 0:
        return "END"
    else:
        return "ProcessFile"

        


    





async def llm_select_files(state: MessagesState,config: RunnableConfig):
    """Generate tool call for retrieval or respond.""" 

    func_name = inspect.currentframe().f_code.co_name

    rt_config = GraphRuntimeConfig(state=state,config=config,current_node=func_name)
    debug_level = rt_config.debug_level

    llmp = rt_config.get_llmp()
    system_prompt = rt_config.get_prompt_template(f"{func_name}.system")
    assert isinstance(system_prompt,PromptTemplateWrap)
    assert isinstance(llmp,LLMProvider)
    system_message_content = system_prompt.format()

    system_msg = SystemMessage(system_message_content)

    # Trim to last human message
    human_last = rt_config.select_last_msg(allow_types=("human",),trim_to=1)[-1]

    
    messages = [system_msg, human_last]


    if debug_level >= 2:
        print(func_name,messages)
    #llm_with_tools = load_chat_model().bind_tools([retrieve]) 
    rt_config.increment_round()

    llm = llmp[func_name]
    llm_with_tools = llm.bind_tools([post_selected_files],tool_choice="post_selected_files") 
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


# Step 1: Build kg based on provided dataset layout
async def llm_build_kg_for_file(state: MessagesState,config: RunnableConfig):
    """Generate tool call for retrieval or respond.""" 
    dataset_id = config["configurable"].get("dataset_id")
    assert isinstance(dataset_id,str),"Must provide valid dataset id."


    func_name = inspect.currentframe().f_code.co_name

    rt_config = GraphRuntimeConfig(state=state,config=config,current_node=func_name)
    debug_level = rt_config.debug_level

    llmp = rt_config.get_llmp()
    system_prompt = rt_config.get_prompt_template(f"{func_name}.system")
    user_request_prompt = rt_config.get_prompt_template(f"{func_name}.user")

    fsd = get_file_status_dict_from_state(state=state)

    dataset_info_dict = dfip.get_dataset_metadata(dataset_id=dataset_id)

    assert isinstance(fsd,dict)
    assert isinstance(dataset_info_dict,dict)

    want_process_files = get_next_want_process_files_from_status(file_status_dict=fsd)

    assert len(want_process_files) > 0

    ds_root_node = dfip.get_dataset_root_node(dataset_id=dataset_id)
    assert isinstance(ds_root_node,DSNode)
    next_file_node = ds_root_node.get_by_path(want_path=want_process_files[0])

    assert isinstance(next_file_node,DSNode)


    assert isinstance(system_prompt,PromptTemplateWrap)
    assert isinstance(llmp,LLMProvider)
    system_message_content = system_prompt.format()

    system_msg = SystemMessage(system_message_content)

    
    # Trim to last human message
    #human_last = rt_config.select_last_msg(allow_types=("human",),trim_to=1)[-1]

    human_last = HumanMessage(content=user_request_prompt.format(
        dataset_title = dataset_info_dict["title"],
        dataset_desc = dataset_info_dict["introduction"],
        dataset_node_desc = await next_file_node.generate_slim_dict(
                trim_prefix=ds_root_node.path, force_contain_path=True, preview_func=preview_dsnode_with_table_preview
            )
    ))
    
    messages = [system_msg, human_last]


    if debug_level >= 2:
        print(func_name,messages)
    #llm_with_tools = load_chat_model().bind_tools([retrieve]) 
    rt_config.increment_round()

    llm = llmp[func_name]
    llm_with_tools = llm.bind_tools([update_graph_defs],tool_choice="update_graph_defs") 
    response = await llm_with_tools.ainvoke(messages)


    fsd[next_file_node.path] = 1

    #state["file_complete_status"] = fsd

    return {"messages": [response],"file_complete_status":fsd}
