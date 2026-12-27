"""Folder locations. Importing this also makes the existing teleop modules importable."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
# Appended in this order: `import main` must resolve to gello_cali, not collect_data.
sys.path += [str(WORKSPACE / "gello_cali/src"), str(WORKSPACE / "collect_data/src")]
