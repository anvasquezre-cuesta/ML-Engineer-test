"""Shared helpers for the evaluation scripts: paths, memory, result files."""

import json
import platform
import resource
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).parent
DATA_DIR = EVAL_DIR / "data"
RESULTS_DIR = EVAL_DIR / "results"
SAMPLE_PDFS_DIR = EVAL_DIR.parent / "sample_pdfs"

BYTES_PER_MB = 1024 * 1024
# getrusage reports the peak resident memory in bytes on macOS and in
# kilobytes on Linux.
RUSAGE_MAXRSS_UNIT_BYTES = 1 if sys.platform == "darwin" else 1024


def peak_memory_mb() -> float:
    """Highest resident memory of this process so far, in MB.

    It only grows, so each configuration whose memory is compared must run in
    its own process (the scripts start one subprocess per configuration).
    """
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(max_rss * RUSAGE_MAXRSS_UNIT_BYTES / BYTES_PER_MB, 1)


def read_sample_pdfs() -> dict[str, bytes]:
    """Return the bytes of every sample PDF, keyed by file name, sorted by name."""
    return {path.name: path.read_bytes() for path in sorted(SAMPLE_PDFS_DIR.glob("*.pdf"))}


def write_results(name: str, results: Any) -> Path:
    """Write ``results`` to ``eval/results/<name>.json`` with run metadata.

    Args:
        name: the file name without extension, e.g. ``"extraction"``.
        results: anything ``json`` can serialise.

    Returns:
        The path written.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    document = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "results": results,
    }
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_results(name: str) -> dict[str, Any]:
    """Read a file written by ``write_results``.

    Raises:
        FileNotFoundError: if that evaluation has not been run yet.
    """
    path = RESULTS_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))
