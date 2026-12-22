"""Run the same single-GPU worker as CoWorld without importing the Python 3.13 package."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[2] /
                       "CoWorld/src/coworld/guidance/solar_split.py"), run_name="__main__")
