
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

from ....classes.judge_result_parser import SingleAskedQuestion
from pylib.langgraph_utils.llm_provider import LLMProvider

from ...action_rt_cls import GraphRuntimeConfig

from ...shared import get_debug_level, get_prompt_template

from pylib.langgraph_utils.prompt import PromptTemplateWrap


import inspect
from ...tools.lg_tools import post_judge_content

from .state import JudgerV1LGState



def router(state: JudgerV1LGState) -> str:
    
    next_node = state["next_lg_node"]

    if next_node in ("__END__","END",""):
        return END
    else:
        return next_node