"""Execute the notebook in this interpreter and check its table against lesson.py."""
from pathlib import Path
from contextlib import redirect_stdout
import io
import nbformat
from nbclient import NotebookClient
from lesson import run

nb = nbformat.read('lesson.ipynb', as_version=4)
NotebookClient(nb, timeout=180, kernel_name="python3").execute()
outputs = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs]
text = "".join(o.text for o in outputs if o.output_type == "stream")
for n, noise in [(2,.01),(2,0.),(1,.01)]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        run(n, noise)
    if buf.getvalue().strip() not in text:
        raise AssertionError("Restore notebook defaults before comparing with the script")
assert any("image/png" in o.get("data",{}) for o in outputs)
Path("output").mkdir(exist_ok=True)
nbformat.write(nb,"output/executed.ipynb")
print("PASS all three notebook tables match script and a figure is displayed")
