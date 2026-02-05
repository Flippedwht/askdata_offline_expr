


from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.graph import MessagesState, StateGraph,END

from .steps import post_judge_content,judge_answers,judge_v1_entrypoint,judge_single_answer,evaluation_router

from .state import JudgerV1LGState

from .router import router

async def generate_graph():
    #graph_builder: StateGraph[ADv1LanggraphState, None, ADv1LanggraphState, ADv1LanggraphState] = StateGraph(ADv1LanggraphState)
    graph_builder = StateGraph(JudgerV1LGState)

    # 2) Nodes
    graph_builder.add_node("judge_v1_entrypoint",judge_v1_entrypoint)
    graph_builder.add_node("evaluation_router",evaluation_router)
    graph_builder.add_node("judge_single_answer", judge_single_answer)

    # 3) Edges
    graph_builder.set_entry_point("judge_v1_entrypoint")
    graph_builder.add_edge("judge_v1_entrypoint", "evaluation_router")
    graph_builder.add_conditional_edges("evaluation_router",router)
    graph_builder.add_conditional_edges("judge_single_answer",router)

    return graph_builder
