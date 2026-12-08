
from langgraph.graph import StateGraph, END

from orchestrator.state import DataAnalystState

from agents.data_analyst_agent import (
    load_dataset_node,
    profiling_node,
    data_quality_node,
    ml_readiness_node,
    generate_report_node,
)


def build_data_analyst_workflow():

    graph = StateGraph(DataAnalystState)

    graph.add_node("load_dataset", load_dataset_node)
    graph.add_node("profiling", profiling_node)
    graph.add_node("data_quality", data_quality_node)
    graph.add_node("ml_readiness", ml_readiness_node)
    graph.add_node("generate_report", generate_report_node)

    graph.set_entry_point("load_dataset")

    graph.add_edge("load_dataset", "profiling")
    graph.add_edge("profiling", "data_quality")
    graph.add_edge("data_quality", "ml_readiness")
    graph.add_edge("ml_readiness", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()


data_analyst_workflow = build_data_analyst_workflow()
