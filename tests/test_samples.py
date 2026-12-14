"""Exercise transcript handling without calling the API or writing to the lab log."""

from pathlib import Path
from unittest.mock import patch

import pytest

import run_samples


@pytest.fixture
def output(tmp_path, monkeypatch):
    """Send every test write to a temporary directory outside the repository."""
    target = tmp_path / "runs" / "buoi1.txt"
    monkeypatch.setattr(run_samples, "OUTPUT", target)
    return target


def completed_case(question):
    """Emit only the lookup markers the runner needs for a successful case."""
    for tool in sorted(dict(run_samples.CASES)[question]):
        print(f"[Tool] {tool}")
    return "DONE: test"


def test_success_saves_exact_stdout(output, capsys):
    """Create the directory on first use and keep the saved trace byte-for-byte."""
    with patch.object(run_samples, "run", side_effect=completed_case):
        assert run_samples.main() == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert captured.out.count("[Final] DONE:") == 3
    assert output.read_bytes() == captured.out.encode("utf-8")


@pytest.mark.parametrize("reply", ["STOPPED: gateway_error", "DONE: Please clarify."])
def test_incomplete_middle_case_preserves_log(output, capsys, reply):
    """An incomplete stock lookup must fail even if the last order succeeds."""
    output.parent.mkdir()
    output.write_bytes(b"previous")

    def partial(question):
        """Simulate the agent stopping after checking only one of two products."""
        if question == run_samples.CASES[1][0]:
            print("[Tool] check_stock SG-100")
            return reply
        return completed_case(question)

    with patch.object(run_samples, "run", side_effect=partial) as agent:
        assert run_samples.main() == 1
        assert agent.call_count == 3
    assert "cases 2" in capsys.readouterr().err
    assert output.read_bytes() == b"previous"


def test_all_stopped_leaves_no_submission(output):
    """A gateway outage must never create a submission file."""
    with patch.object(run_samples, "run", return_value="STOPPED: gateway_error"):
        assert run_samples.main() == 1
    assert not output.exists()


def test_failed_replace_keeps_previous_log(output):
    """Clean up the temporary transcript if the filesystem rejects the rename."""
    output.parent.mkdir()
    output.write_bytes(b"previous")
    with patch.object(run_samples, "run", side_effect=completed_case), \
            patch.object(Path, "replace", side_effect=OSError("rename failed")):
        assert run_samples.main() == 1
    assert list(output.parent.iterdir()) == [output]
    assert output.read_bytes() == b"previous"
