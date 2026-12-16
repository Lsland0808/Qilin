import os
import runpy
from pathlib import Path

os.environ["QILIN_E1_SCENE"] = "recommendation"
os.environ["E1_DUAL"] = "1"
runpy.run_path(str(Path(__file__).with_name("queue_search.py")), run_name="__main__")
