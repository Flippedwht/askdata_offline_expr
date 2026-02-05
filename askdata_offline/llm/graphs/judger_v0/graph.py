


from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.graph import MessagesState, StateGraph,END

from .steps import post_judge_content,judge_answers

async def generate_graph():

    graph_builder = StateGraph(MessagesState)

    # 2) Nodes
    graph_builder.add_node("judge_answers", judge_answers)
    graph_builder.add_node("post_tools", ToolNode([post_judge_content]))

    # 3) Edges
    graph_builder.set_entry_point("judge_answers")
    graph_builder.add_edge("judge_answers", "post_tools")
    graph_builder.add_edge("post_tools", END)

    return graph_builder
