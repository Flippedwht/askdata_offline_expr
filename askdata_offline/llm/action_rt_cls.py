from dataclasses import dataclass
from typing import Any, Callable

from langgraph.graph import MessagesState
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig

from pylib.langgraph_utils.prompt import PromptTemplateWrap  
from pylib.langgraph_utils.llm_provider import LLMProvider

from pylib.langgraph_utils.rt_config_type import GraphRuntimeConfig


# class GraphRuntimeConfig:

#     def __init__(self,state: MessagesState,config: RunnableConfig, current_node:str) -> None:
        
#         self.current_node = current_node
#         self.state = state
#         self.config = config
    

#     @property
#     def current_round(self):
#         return self.config.get("configurable",{}).get("current_round", 0)
    
#     def set_config_entry(self,key:str,value):
#         if not isinstance(self.config.get("configurable"),dict):
#             self.config["configurable"] = {}
#         self.config["configurable"][key] = value
    
#     def get_config_entry(self,key:str,default_val:Any = None):
#         if not isinstance(self.config.get("configurable"),dict):
#             self.config["configurable"] = {}
        
#         return self.config["configurable"].get(key,default_val)

#     def increment_round(self):
#         self.set_config_entry("current_round",self.current_round+1)

#     @property
#     def debug_level(self):
#         return self.config.get("configurable",{}).get("debug_level", 0)

#     @property
#     def max_rounds(self):
#         return self.config.get("configurable",{}).get("max_rounds", 0)
#     @property
#     def reached_max_round(self):
#         return self.current_round >= self.max_rounds
    
#     @property
#     def session_id(self):
#         return self.config.get("configurable",{}).get("thread_id", None)

    

#     def get_llmp(self) -> None|LLMProvider:

#         return self.config.get("configurable",{}).get("llmp")
    
#     def get_prompt_template(self, prompt_key:str):
#         if not isinstance(self.config.get("configurable",{}).get("PromptDict"), dict): # pyright: ignore[reportTypedDictNotRequiredAccess]
#             raise ValueError(f"Cannot find PromptDict in running configs.")

#         prompt_dict = self.config.get("configurable",{}).get("PromptDict") # pyright: ignore[reportTypedDictNotRequiredAccess]

        

#         if not isinstance(prompt_dict.get(prompt_key), PromptTemplateWrap):
#             raise ValueError(f"Cannot find {prompt_key} within prompt dict.")

#         return prompt_dict.get(prompt_key)

#     def filter_history_msg(self, select_func:Callable[[BaseMessage],bool], trim_to:int = 10) -> list[BaseMessage]:
#         messages:list[BaseMessage] = [m for m in self.state["messages"] if select_func(m)][-(trim_to):] # type: ignore

#         return messages
    
#     def select_last_msg(self, allow_types:tuple[str, ...] = ("human",), disallow_types:tuple[str, ...] = (), trim_to:int = 10)-> list[BaseMessage]:

#         return self.filter_history_msg(select_func= lambda x: (len(allow_types) <= 0 or x.type in allow_types) and
#                                         (len(disallow_types) <=0 or x.type not in disallow_types),trim_to=trim_to)
    
