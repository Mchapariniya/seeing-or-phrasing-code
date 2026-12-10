"""Project root shared by all scripts: the folder that contains `pipeline/` (this release folder), unless SI_ROOT names another one.
Everything is read and written below it: data/, models/, code/, pipeline/manifests, pipeline/results."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("SI_ROOT") or Path(__file__).resolve().parents[2])
