"""Record a complete Lab 1 transcript from the FIT-HCMUS model server."""

import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from sentineldesk.agent import run
from sentineldesk.llm import MODEL

OUTPUT = Path(__file__).resolve().parent / "runs" / "buoi1.txt"

# A DONE reply can also be a clarification. Require the actual lookups for each case.
CASES = [
    ("Đơn SN1001, số điện thoại 0000000001 giao chưa?", {"track_order SN1001"}),
    ("Thiết bị SG-100 và FW-200 còn hàng không?", {"check_stock SG-100", "check_stock FW-200"}),
    ("Tra đơn SN9999 với số điện thoại 0000000001 giúp tôi.", {"track_order SN9999"}),
]


def save_transcript(text: str) -> None:
    """Replace the previous transcript only after the new file is fully written."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # Staging on the same filesystem makes the final rename atomic.
    with TemporaryDirectory(dir=OUTPUT.parent) as staging:
        temporary = Path(staging) / OUTPUT.name
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(OUTPUT)


def main() -> int:
    """Show all three cases and return a nonzero exit status for incomplete runs."""
    header = f"SentinelDesk Lab 1 | REAL model: {MODEL}\n"
    print(header, end="", flush=True)
    transcript = [header]
    failed = []
    for i, (question, required) in enumerate(CASES, 1):
        banner = f"\n{'=' * 50}\nCASE {i}: {question}\n"
        print(banner, end="", flush=True)
        trace = StringIO()
        with redirect_stdout(trace):
            answer = run(question)
            print("[Final]", answer)
        output = trace.getvalue()
        print(output, end="", flush=True)
        transcript.extend([banner, output])
        lines = set(output.splitlines())
        if not answer.startswith("DONE:") or any(f"[Tool] {tool}" not in lines for tool in required):
            failed.append(str(i))

    if failed:
        print(f"Incomplete cases {', '.join(failed)}. Transcript not saved.", file=sys.stderr)
        return 1
    try:
        save_transcript("".join(transcript))
    except OSError as exc:
        print(f"Could not save transcript: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
