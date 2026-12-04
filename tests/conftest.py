import sys
from pathlib import Path

# Service tests live in services/*/tests and run per service (see Makefile),
# because every service is a top-level package named `app`. Tests here cover
# the repo-level tooling: the eval metrics and the scripts.
EVALS_PATH = Path(__file__).resolve().parents[1] / "evals"
sys.path.insert(0, str(EVALS_PATH))
