"""Print reproducible synthetic routing measurements as JSON."""

import sys

from inference_selector.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
