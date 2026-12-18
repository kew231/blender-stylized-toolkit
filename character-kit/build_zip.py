"""Use the same reproducible packager as the Blender integration tests."""
from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parent / "qa" / "build_freeform.py"), run_name="__main__")
