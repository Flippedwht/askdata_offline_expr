


from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.graph import MessagesState, StateGraph,END

from .steps import update_graph_defs,llm_build_kg

async def generate_graph():

    graph_builder = StateGraph(MessagesState)

    # 2) Nodes
    graph_builder.add_node("llm_build_kg", llm_build_kg)
    graph_builder.add_node("post_tools", ToolNode([update_graph_defs]))

    # 3) Edges
    graph_builder.set_entry_point("llm_build_kg")
    graph_builder.add_edge("llm_build_kg", "post_tools")
    graph_builder.add_edge("post_tools", END)

    return graph_builder
