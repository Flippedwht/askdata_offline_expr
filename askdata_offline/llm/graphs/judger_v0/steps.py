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

from pylib.langgraph_utils.llm_provider import LLMProvider

from ...action_rt_cls import GraphRuntimeConfig

from ...shared import get_debug_level, get_prompt_template

from pylib.langgraph_utils.prompt import PromptTemplateWrap


import inspect
from ...tools.lg_tools import post_judge_content


# Step 1: Search related question within mmlu library
async def judge_answers(state: MessagesState,config: RunnableConfig):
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
    llm_with_tools = llm.bind_tools([post_judge_content],tool_choice="post_judge_content") 
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}
