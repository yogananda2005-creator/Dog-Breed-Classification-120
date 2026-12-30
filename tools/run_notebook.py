"""Execute a notebook with nbclient and save the executed copy.

Usage: python tools/run_notebook.py <in.ipynb> <out.ipynb> [timeout_seconds]
Stops at the first failing cell and prints the traceback.
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
nb = nbformat.read(src, as_version=4)
client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(src.parent)}})
try:
    client.execute()
    status = 0
except CellExecutionError as exc:
    print(str(exc)[-3000:])
    status = 1
finally:
    dst.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, dst)
    print("saved", dst)
sys.exit(status)
