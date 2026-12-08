"""Where the source data lives.

Every path derives from one root, the folder that holds `esco/`,
`us-layer-data/`, `cv-bench/` and `jobs-bench/`. It defaults to the parent of
this project and can be set with the HALO_DATA_ROOT environment variable, so
no machine-specific path is written anywhere in the code or its outputs.
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("HALO_DATA_ROOT", PROJECT.parent)).resolve()
OUT = Path(os.environ.get("HALO_OUT", PROJECT / "out")).resolve()

LANGS = ("en", "es", "pt")
ESCO_VERSION = "1.2.1"
ONET_VERSION = "31.0"


def esco_dir(lang: str) -> Path:
    return DATA / "esco" / f"ESCO dataset - v{ESCO_VERSION} - classification - {lang} - csv"


def esco_csv(name: str, lang: str) -> Path:
    """`esco_csv('occupations', 'pt')` -> .../occupations_pt.csv"""
    return esco_dir(lang) / f"{name}_{lang}.csv"


ONET_DIR = DATA / "us-layer-data" / "onet-31.0"
CROSSWALK_CSV = DATA / "us-layer-data" / "esco-onet" / "ONET_Occupations_0_updated.csv"

# Private benchmark material: read for aggregate statistics only, never copied
# into any output (see README, "What never leaves the bench folders").
CV_BENCH = DATA / "cv-bench"
JOBS_BENCH = DATA / "jobs-bench"
