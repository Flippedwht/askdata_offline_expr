


from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.graph import MessagesState, StateGraph,END

from .steps import update_graph_defs,llm_build_kg_for_file,llm_select_files,post_selected_files,route_next_step

async def generate_graph():

    graph_builder = StateGraph(MessagesState)

    # 2) Nodes
    graph_builder.add_node("llm_select_files", llm_select_files)
    graph_builder.add_node("llm_build_kg",llm_build_kg_for_file)
    graph_builder.add_node("post_file_tools", ToolNode([post_selected_files]))
    graph_builder.add_node("kg_build_tool",ToolNode([update_graph_defs]))

    # 3) Edges
    graph_builder.set_entry_point("llm_select_files")
    graph_builder.add_edge("llm_select_files", "post_file_tools")
    graph_builder.add_edge("llm_build_kg","kg_build_tool")
    graph_builder.add_conditional_edges(
        "kg_build_tool",
        route_next_step,
        {"END": END, "ProcessFile": "llm_build_kg"},
    )
    #graph_builder.add_edge("post_file_tools", END)
    graph_builder.add_conditional_edges(
        "post_file_tools",
        route_next_step,
        {"END": END, "ProcessFile": "llm_build_kg"},
    )
    return graph_builder
