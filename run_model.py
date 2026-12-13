"""Entry point for the hub's weekly GitHub Actions workflow.

Run from the root of a swedish_forecasting_hub checkout:

    python path/to/run_model.py REFERENCE_DATE MODEL_ID --output PATH

Equivalent to ``flu-hybrid forecast``. Works whether or not the package is
installed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flu_hybrid.cli import main  # noqa: E402

if __name__ == "__main__":
    main(["forecast", *sys.argv[1:]])
