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
from langgraph.graph import MessagesState, StateGraph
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
from langgraph.graph import MessagesState

from langchain_core.messages import ToolCall
import uuid
import os

from ...shared import llmp
from pylib.langgraph_utils.prompt import PromptTemplateWrap

from ...shared import get_prompt_template,get_debug_level

# Step 1: Generate an AIMessage that may include a tool-call to be sent.
async def simple_ask_llm(state: MessagesState,config: RunnableConfig):
    """Generate tool call for retrieval or respond.""" 

    template:PromptTemplateWrap = get_prompt_template(config=config,prompt_key="default")

    debug_level = get_debug_level(config=config)


    system_message_content = template.format(    )

    system_msg = SystemMessage(system_message_content)

    # Trim to last human message
    human_last = [m for m in state["messages"] if m.type == "human"][-1]
    messages = [system_msg, human_last]


    if debug_level >= 2:
        print("simple_ask_llm",messages)
    #llm_with_tools = load_chat_model().bind_tools([retrieve]) 
    #messages = init_query_input(state["messages"])# prompt
    response = await llmp.get_llm().ainvoke(messages)
    return {"messages": [response]}



async def generate_graph():

    
    # # Step 2: Execute the retrieval.
    # tools = ToolNode([retrieve])
    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node(simple_ask_llm)
    # graph_builder.add_conditional_edges(
    #     "query_or_respond",
    #     call_tools_condition,
    #     {"generate": "generate", "tools": "tools"},
    # )
    # graph_builder.add_edge("tools", "generate")

    
    graph_builder.set_entry_point("simple_ask_llm")
    # graph_builder.add_edge("generate", END)

    return graph_builder

