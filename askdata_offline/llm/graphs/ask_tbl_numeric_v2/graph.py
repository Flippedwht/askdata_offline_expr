


from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.graph import MessagesState, StateGraph,END

from ...tools.lg_tools import post_questions

from .steps import search_related_question,create_questions,create_questions2,retrieve_mmlu_question

async def generate_graph():

    graph_builder = StateGraph(MessagesState)

    # 2) Nodes
    graph_builder.add_node("search_related_question", search_related_question)
    graph_builder.add_node("retrieve_mmlu", ToolNode([retrieve_mmlu_question]))
    graph_builder.add_node("create_questions", create_questions)
    graph_builder.add_node("create_questions2", create_questions2)
    graph_builder.add_node("post_tools", ToolNode([post_questions]))
    graph_builder.add_node("post_tools2", ToolNode([post_questions]))

    # 3) Edges
    graph_builder.set_entry_point("search_related_question")
    graph_builder.add_edge("search_related_question", "retrieve_mmlu")
    graph_builder.add_edge("retrieve_mmlu", "create_questions")
    graph_builder.add_edge("create_questions", "post_tools")
    graph_builder.add_edge("post_tools", "create_questions2")

    if False:
        graph_builder.add_conditional_edges(
            "create_questions",
            tools_condition,                  # returns "post_tools" if there are tool calls
            {"tools": "post_tools", "__end__": END},
        )
    else:
        
        graph_builder.add_edge("create_questions2", "post_tools2")
    graph_builder.add_edge("post_tools2", END)

    return graph_builder
