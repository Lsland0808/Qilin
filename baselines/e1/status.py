import sys
from pathlib import Path

print(
    (
        Path("/root/lixuanlin/project1/runs/e1-search") / sys.argv[1] / "status.json"
    ).read_text()
)
