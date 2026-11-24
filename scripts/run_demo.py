"""
Before/after demo entry point kept for the README and older instructions.
Same as `docsync demo`: builds a real 3-commit git repo in demo_output/demo_repo, checks C0->C1 (refactor)
and C1->C2 (breaking change), writes JSON/Markdown reports and a fix patch, and applies the patch with git.
Usage: python scripts/run_demo.py [--mode fast|full] [--provider gemini|ollama]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docsync.demo import run_demo  # noqa: E402

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["fast", "full"], default="fast")
    ap.add_argument("--provider", choices=["gemini", "ollama"])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "demo_output"))
    args = ap.parse_args()
    run_demo(mode=args.mode, provider=args.provider, out_dir=args.out)
