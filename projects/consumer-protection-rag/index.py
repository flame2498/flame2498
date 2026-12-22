"""Build local indexes using a sample or user-selected document directory."""

import argparse
from pathlib import Path

from consumer_search import ROOT, build_dense, build_index

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "examples")
    parser.add_argument("--dense", action="store_true", help="Also embed the pages with MiniLM")
    args = parser.parse_args()
    print(build_index(args.folder, progress=print))
    if args.dense:
        print(f"Indexed {build_dense()} vector chunks.")
