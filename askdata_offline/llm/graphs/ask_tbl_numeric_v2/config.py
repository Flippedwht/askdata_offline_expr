from dataclasses import dataclass
from pylib.langgraph_utils.prompt import PromptTemplateWrap


@dataclass
class AskDSQst1Config:

    max_rounds:int = 20

    