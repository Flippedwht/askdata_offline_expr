


from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.graph import MessagesState, StateGraph,END

from ...tools.lg_tools import post_questions

from .steps import post_metapath_knowledge,create_questions,find_meta_knowledge,create_questions2

async def generate_graph():

    graph_builder = StateGraph(MessagesState)

    # 2) Nodes
    graph_builder.add_node("find_meta_knowledge", find_meta_knowledge)
    graph_builder.add_node("post_found_knowledge", ToolNode([post_metapath_knowledge]))
    graph_builder.add_node("create_questions", create_questions)
    graph_builder.add_node("post_tools", ToolNode([post_questions]))
    
    graph_builder.add_node("create_questions2", create_questions2)
    graph_builder.add_node("post_tools2", ToolNode([post_questions]))

    # 3) Edges
    graph_builder.set_entry_point("find_meta_knowledge")
    graph_builder.add_edge("find_meta_knowledge", "post_found_knowledge")
    graph_builder.add_edge("post_found_knowledge", "create_questions")
    graph_builder.add_edge("create_questions", "post_tools")
    
    graph_builder.add_edge("post_tools", "create_questions2")
    graph_builder.add_edge("create_questions2", "post_tools2")
    graph_builder.add_edge("post_tools2",END)
    
        
        

    return graph_builder
