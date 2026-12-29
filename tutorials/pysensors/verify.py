"""Check a fresh portable copy using the active environment. No downloads."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
assert __debug__
with tempfile.TemporaryDirectory(dir=root) as name:
    work = Path(name)
    for src in [*root.glob("*.py"),root/"lesson.ipynb",root/"data"]:
        if src.is_dir():
            shutil.copytree(src,work/src.name)
        else:
            shutil.copyfile(src,work/src.name)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(PIP_NO_INDEX="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(work/"mpl"),
               IPYTHONDIR=str(work/"ipython"), JUPYTER_RUNTIME_DIR=str(work/"runtime"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def call(*cmd):
        result = subprocess.run([sys.executable,"-B",*cmd], cwd=work, env=env,
                                check=True, stdout=subprocess.PIPE,text=True)
        print(*cmd, (result.stdout.strip().splitlines() or ["OK"])[-1])
        return result.stdout
    primary = call("lesson.py")
    assert primary == call("lesson.py","--inputs","data/two/initial.csv","--out","custom")
    call("lesson.py","--noise","0","--out","exact")
    call("lesson.py","--budget","1","--out","one")
    call("checks.py")
    call("restricted.py")
    call("check_restricted.py")
    call("run_notebook.py")
    call("handout.py")
    assert (work/"LESSON.pdf").read_bytes().startswith(b"%PDF")
    print("PASS clean directory, generated and replacement inputs, parameter changes, notebook and PDF")
