"""Stable SL-head entry point; settings live in train_optfm_cfl.py."""

import runpy
from pathlib import Path


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("train_optfm_cfl.py")), run_name="__main__")
