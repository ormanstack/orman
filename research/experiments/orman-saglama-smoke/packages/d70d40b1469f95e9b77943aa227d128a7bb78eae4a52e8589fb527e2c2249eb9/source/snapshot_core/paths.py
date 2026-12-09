"""Fresh research data; never open or migrate the previous product DB."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('ORMAN_DATA') if os.environ.get('ORMAN_LAB_PACKAGE') and os.environ.get('ORMAN_DATA') else os.environ.get('ORMAN_RESEARCH_DATA',ROOT.parent/'orman-research-data')).expanduser().resolve()
