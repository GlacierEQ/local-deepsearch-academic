from academic_deepsearch.reports.academic import format_chat_as_report
from tests.fakes import FailingLLM, FakeLLM


def test_empty_history():
    assert format_chat_as_report([], FakeLLM()) == "No conversation to report."


def test_formats_and_strips_think_tags():
    llm = FakeLLM(replies=["<think>nope</think>\nFormal section"])
    result = format_chat_as_report(
        [{"role": "user", "content": "what is lstm?"}, {"role": "assistant", "content": "A RNN."}],
        llm,
    )
    assert result == "Formal section"
    assert llm.prompts


def test_llm_failure_returns_error_string():
    result = format_chat_as_report([{"role": "user", "content": "q"}], FailingLLM())
    assert result.startswith("Error:")
