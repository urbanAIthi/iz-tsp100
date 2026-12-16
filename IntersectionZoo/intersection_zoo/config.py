from dotenv import load_dotenv
import os
import warnings
from pathlib import Path

load_dotenv()  # Load environment variables from .env file


def _root_path() -> str:
    """Repository root (holds ``dataset/`` and ``resources/``).

    ``INTERSECTION_ZOO_ROOT_PATH`` if set; else the deprecated
    ``INTERSECTION_ZOO_PATH``; else this checkout.
    """
    root = os.getenv("INTERSECTION_ZOO_ROOT_PATH")
    if root is None and os.getenv("INTERSECTION_ZOO_PATH") is not None:
        warnings.warn(
            "INTERSECTION_ZOO_PATH is deprecated; set INTERSECTION_ZOO_ROOT_PATH instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        root = os.getenv("INTERSECTION_ZOO_PATH")
    return str(Path(root) if root else Path(__file__).resolve().parents[1])


ROOT_PATH: str = _root_path()

GLOBAL_MAX_SPEED = 45.0
GLOBAL_MAX_LANE_LENGTH = 30000

SPEED_NORMALIZATION = 15
LANE_LENGTH_NORMALIZATION = 250

TL_CYCLE_NORMALIZATION = 100
MAX_TL_CYCLE = 600

MOVES_ROAD_GRADE_RESOLUTION = 5

REGULAR = "regular_guided_vehicles"
ELECTRIC = "electric_guided_vehicles"

GUI_SETTINGS_FILE = Path("resources/sumo_static/gui.xml")

WHITE = (255, 255, 255)
CYAN = (0, 255, 255)
RED = (255, 0, 0)
YELLOW = (255, 255, 51)
GREEN = (0, 255, 0)