from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from academic_deepsearch.pipeline.context import PipelineContext
from academic_deepsearch.pipeline.nodes import make_nodes
from academic_deepsearch.pipeline.state import ResearchState


def compile_graph(ctx: PipelineContext):
    nodes = make_nodes(ctx)
    builder = StateGraph(ResearchState)
    builder.add_node("start_search", nodes["start_search"])
    builder.add_node("semantic_scholar_search", nodes["semantic_scholar_search"])
    builder.add_node("filter_by_relevance", nodes["filter_by_relevance"])
    builder.add_node("build_raptor_index", nodes["build_raptor_index"])
    builder.add_edge(START, "start_search")
    builder.add_edge("start_search", "semantic_scholar_search")
    builder.add_edge("semantic_scholar_search", "filter_by_relevance")
    builder.add_edge("filter_by_relevance", "build_raptor_index")
    builder.add_edge("build_raptor_index", END)
    return builder.compile()
