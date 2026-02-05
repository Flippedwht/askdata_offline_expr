from dataclasses import dataclass, field
from typing import Annotated, Any, Dict, TypedDict, List

from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    AIMessage,
    HumanMessage,
    ToolMessage,
    trim_messages,
    merge_message_runs
)
from langgraph.graph import add_messages  # built-in reducer for messages


from pylib.langgraph_utils.state_operate import reset_or_add,ForceSetListContent


class JudgerV1LGState(TypedDict):
    # Will be merged with the built-in "append messages" reducer
    messages: Annotated[List[BaseMessage], add_messages]

    # Append lists via operator.add: old + new
    worked_lg_nodes: Annotated[List[str], reset_or_add]
    counter: int
    next_lg_node:str


    completed_keys:Annotated[List[str], reset_or_add]

    error_digist:str|None 
    lang_context:str|None
    


    