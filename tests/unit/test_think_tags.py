from academic_deepsearch.qa.answer import strip_think_tags


def test_multiline_think_tags_removed():
    text = "Hello\n<think>\nsecret\nplan\n</think>\nWorld"
    assert strip_think_tags(text) == "Hello\n\nWorld"


def test_no_tags_unchanged_except_strip():
    assert strip_think_tags("  just text  ") == "just text"
