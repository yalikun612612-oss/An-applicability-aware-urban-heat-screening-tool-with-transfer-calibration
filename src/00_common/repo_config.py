"""Release helper (added in S07): reads config/paths.yaml. Copy config/paths.example.yaml to config/paths.yaml and fill in local paths."""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_FILE = Path(__file__).resolve().parents[2] / "config" / "paths.yaml"
CFG = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
REBUILD_ROOT = Path(CFG["rebuild_root"])               # folder holding the analysis outputs (03_Results/...)
V1_PACKAGE_ROOT = Path(CFG["v1_package_root"])         # layout of the first-submission analysis package (raw and intermediate data)
SUPPLEMENTARY_ROOT = Path(CFG["supplementary_root"])   # layout of the supplementary-analysis package (OSM processing)
