from __future__ import annotations

import os
from datetime import datetime
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

from academic_deepsearch import (
    DEFAULT_PUBLISHERS,
    ResearchConfig,
    ResearchPipeline,
    answer_question,
    format_chat_as_report,
    generate_bibliography_pdf,
    generate_mermaid_diagram,
    generate_pdf_report,
    health_check,
    list_models,
    render_mermaid_to_image,
)
from academic_deepsearch.llm import create_chat_model, server_root
from academic_deepsearch.progress import ProgressReporter
from academic_deepsearch.qa.answer import collect_source_urls
from academic_deepsearch.search.mock import MockSearcher
from academic_deepsearch.search.semantic_scholar import SemanticScholarSearcher

load_dotenv()


class StreamlitReporter:
    def write(self, message: str) -> None:
        st.write(message)

    def info(self, message: str) -> None:
        st.info(message)

    def warn(self, message: str) -> None:
        st.warning(message)

    def error(self, message: str) -> None:
        st.error(message)

    def progress(self, fraction: float, text: str = "") -> None:
        st.write(text)


def _env_url(name: str, default: str) -> str:
    return os.environ.get(name, default)


def main() -> None:
    st.set_page_config(layout="wide", page_title="Academic Deep Search")
    st.title("📚 Academic Deep Search & QA with RAPTOR")
    st.markdown("Powered by llama.cpp server and the Semantic Scholar API")

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid4())
        st.session_state.messages = []
        st.session_state.research_done = False
        st.session_state.final_state = None
        st.session_state.model_config = {}
        st.session_state.used_sources = None

    default_llm_url = _env_url("LLAMA_CPP_BASE_URL", "http://127.0.0.1:8080/v1")
    default_embed_url = _env_url("LLAMA_CPP_EMBED_BASE_URL", default_llm_url)

    with st.sidebar:
        st.header("1. Research Parameters")

        debug_mode = st.checkbox("Enable Debug Mode (use mock data)", value=False)
        st.session_state.debug_mode = debug_mode
        if debug_mode:
            st.warning("Debug mode is ON. Live Semantic Scholar data will not be fetched.")

        query = st.text_input(
            "Academic Topic (searches Semantic Scholar)",
            "indoor air quality monitoring using machine learning",
        )

        publishers = st.multiselect(
            "Filter by Publisher",
            options=DEFAULT_PUBLISHERS,
            default=DEFAULT_PUBLISHERS,
        )
        st.info(
            "Filtering is based on journal metadata from the API. Papers without abstracts are discarded."
        )

        max_results = st.slider(
            "Max Papers to Find", min_value=10, max_value=5000, value=100, step=10
        )

        st.header("2. llama.cpp Server")
        llm_base_url = st.text_input("Chat server URL", default_llm_url)
        embed_base_url = st.text_input("Embeddings server URL", default_embed_url)
        api_key = st.text_input(
            "API key (optional)",
            os.environ.get("LLAMA_CPP_API_KEY", "sk-no-key"),
            type="password",
        )

        chat_ok = health_check(llm_base_url)
        embed_ok = health_check(embed_base_url)
        if chat_ok:
            st.success(f"Chat server healthy at {server_root(llm_base_url)}")
        else:
            st.error(f"Chat server not reachable at {server_root(llm_base_url)}/health")
        if embed_base_url.rstrip("/") != llm_base_url.rstrip("/"):
            if embed_ok:
                st.success(f"Embeddings server healthy at {server_root(embed_base_url)}")
            else:
                st.warning(
                    f"Embeddings server not reachable at {server_root(embed_base_url)}/health"
                )

        chat_models = list_models(llm_base_url, api_key=api_key)
        embed_models = list_models(embed_base_url, api_key=api_key)
        if chat_models:
            model_name = st.selectbox("Chat / relevance / report model", chat_models, index=0)
            summary_model_name = st.selectbox("Summary model", chat_models, index=0)
        else:
            st.warning("No models from chat server. Enter a model id manually.")
            model_name = st.text_input("Chat / relevance / report model", "local")
            summary_model_name = st.text_input("Summary model", "local")

        if embed_models:
            embeddings_model_name = st.selectbox("Embeddings model", embed_models, index=0)
        else:
            embeddings_model_name = st.text_input("Embeddings model", "local")

        if model_name:
            st.session_state.model_config = {
                "model_name": model_name,
                "summary_model_name": summary_model_name,
                "embeddings_model_name": embeddings_model_name,
                "llm_base_url": llm_base_url,
                "embed_base_url": embed_base_url,
                "api_key": api_key,
            }

        st.header("3. Start Research")
        if st.button("Start Research Pipeline"):
            if not st.session_state.model_config.get("model_name"):
                st.error("Please configure the llama.cpp server before starting.")
            else:
                st.session_state.research_done = False
                st.session_state.messages = []
                st.session_state.used_sources = set()
                cfg = st.session_state.model_config
                config = ResearchConfig(
                    query=query,
                    publishers=publishers,
                    max_results=max_results,
                    llm_base_url=cfg["llm_base_url"],
                    embed_base_url=cfg["embed_base_url"],
                    api_key=cfg["api_key"],
                    chat_model=cfg["model_name"],
                    summary_model=cfg["summary_model_name"],
                    embedding_model=cfg["embeddings_model_name"],
                    session_id=st.session_state.session_id,
                    debug=debug_mode,
                )
                searcher = MockSearcher() if debug_mode else SemanticScholarSearcher()
                reporter: ProgressReporter = StreamlitReporter()
                with st.container():
                    with st.spinner("Running deep research pipeline..."):
                        pipeline = ResearchPipeline(
                            config,
                            searcher=searcher,
                            reporter=reporter,
                            session_id=st.session_state.session_id,
                        )
                        result = pipeline.run()
                        st.session_state.final_state = result.as_state()
                        if result.raptor_index:
                            st.session_state.research_done = True
                            st.rerun()
                        else:
                            st.error(
                                "Research pipeline failed to build an index. Check logs for errors."
                            )

    if st.session_state.research_done:
        st.header("Conversational QA")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask a question about the papers..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    raptor_index = st.session_state.final_state["raptor_index"]
                    retrieved_docs = raptor_index.retrieve(prompt)
                    if st.session_state.used_sources is None:
                        st.session_state.used_sources = set()
                    st.session_state.used_sources.update(collect_source_urls(retrieved_docs))
                    cfg = st.session_state.model_config
                    llm = create_chat_model(
                        ResearchConfig(
                            llm_base_url=cfg["llm_base_url"],
                            api_key=cfg["api_key"],
                            chat_model=cfg["model_name"],
                        )
                    )
                    response_content = answer_question(prompt, llm, retrieved_docs)
                    st.markdown(response_content)

            st.session_state.messages.append({"role": "assistant", "content": response_content})
            st.rerun()

        with st.expander("Export Options & Summary"):
            mermaid_code = generate_mermaid_diagram(st.session_state.final_state)
            st.code(mermaid_code, language="mermaid")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("Export Full Report (Chat, Diagram, References)"):
                    mermaid_bytes = None
                    if st.session_state.final_state:
                        with st.spinner("Generating pipeline diagram..."):
                            mermaid_bytes = render_mermaid_to_image(mermaid_code)

                    with st.spinner("Formatting chat into an academic report..."):
                        cfg = st.session_state.model_config
                        llm = create_chat_model(
                            ResearchConfig(
                                llm_base_url=cfg["llm_base_url"],
                                api_key=cfg["api_key"],
                                chat_model=cfg["model_name"],
                            )
                        )
                        report_content = format_chat_as_report(
                            chat_history=st.session_state.messages, llm=llm
                        )

                    with st.spinner("Generating PDF report..."):
                        pdf_bytes = generate_pdf_report(
                            report_content=report_content,
                            used_sources=list(st.session_state.used_sources or []),
                            mermaid_image_bytes=mermaid_bytes,
                        )
                        st.download_button(
                            label="Download Report PDF",
                            data=pdf_bytes,
                            file_name=f"full_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf",
                        )
            with col2:
                if st.button("Export Full Bibliography"):
                    final_state = st.session_state.final_state
                    bib_pdf_bytes = generate_bibliography_pdf(
                        final_papers=final_state.get("relevant_docs", []),
                        publisher_discards=final_state.get("publisher_discard_log", []),
                        relevance_discards=final_state.get("relevance_discard_log", []),
                        unreadable_discards=final_state.get("unreadable_discard_log", []),
                    )
                    st.download_button(
                        label="Download Bibliography PDF",
                        data=bib_pdf_bytes,
                        file_name=f"full_bibliography_{datetime.now().strftime('%Y%m%d')}.pdf",
                        mime="application/pdf",
                    )

    elif "final_state" in st.session_state and st.session_state.final_state is not None:
        st.error(
            "Research complete, but no valid papers were indexed. Please check the logs above and try adjusting your query or publisher filters."
        )
        with st.expander("View Execution Flow & Discard Log"):
            mermaid_code = generate_mermaid_diagram(st.session_state.final_state)
            st.code(mermaid_code, language="mermaid")
            st.write("Publisher Discard Log:")
            st.json(st.session_state.final_state.get("publisher_discard_log", []))
            st.write("Relevance Discard Log:")
            st.json(st.session_state.final_state.get("relevance_discard_log", []))
            st.write("Unreadable/Missing Abstract Log:")
            st.json(st.session_state.final_state.get("unreadable_discard_log", []))

    else:
        st.info(
            "Configure your research and llama.cpp server in the sidebar, then click 'Start Research Pipeline'."
        )


if __name__ == "__main__":
    main()
