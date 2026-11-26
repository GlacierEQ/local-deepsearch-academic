from academic_deepsearch.progress import NullReporter, RecordingReporter


def test_null_reporter_is_silent():
    NullReporter().write("x")
    NullReporter().info("x")
    NullReporter().warn("x")
    NullReporter().error("x")
    NullReporter().progress(0.5, "x")


def test_recording_reporter_stores_events():
    reporter = RecordingReporter()
    reporter.write("w")
    reporter.info("i")
    reporter.warn("n")
    reporter.error("e")
    reporter.progress(0.2, "p")
    assert reporter.writes == ["w"]
    assert reporter.infos == ["i"]
    assert reporter.warnings == ["n"]
    assert reporter.errors == ["e"]
    assert reporter.progress_events == [(0.2, "p")]
