"""Run the main Q-Compass inference CLI from the scripts directory."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "infer_iqa.py"), run_name="__main__")
