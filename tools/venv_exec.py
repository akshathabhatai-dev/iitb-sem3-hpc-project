"""Run a module of this project inside its venv, started from the BASE interpreter (for profilers).

    <base python.exe> tools/venv_exec.py -m tools.profile_run --config ...

Why: the uv venv's Scripts\\python.exe is a launcher that starts the base interpreter as a
child process, so a profiler attached to it profiles the launcher. Launching the base
interpreter directly needs the venv activated some other way, and Nsight Compute / Nsight
Systems do not forward the __PYVENV_LAUNCHER__ variable the launcher relies on. This
bootstrap activates the venv explicitly instead -- no environment variables involved:
  - the venv's site-packages (with .pth processing) and the repo root go on sys.path;
  - tools/ (this script's folder, put first on sys.path by Python) is removed, so no module in it
    can shadow a stdlib module of the same name.
Spawned DataLoader workers need nothing extra: multiprocessing starts them from this same base
interpreter and ships the parent's sys.path to each child. (Pointing workers at the venv
launcher instead breaks them: queue handles are duplicated into the launcher, not the real
interpreter -> "OSError: [WinError 6] The handle is invalid".)
"""

import runpy
import site
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENV = ROOT / ".venv"

sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
# what a venv does: prefix -> the venv, so sysconfig paths (e.g. triton-windows locating its
# bundled CUDA toolchain via sysconfig "platlib") resolve inside .venv, not the base install
sys.prefix = sys.exec_prefix = str(VENV)
import sysconfig  # noqa: E402

if getattr(sysconfig, "_CONFIG_VARS", None) is not None:  # drop values cached with the old prefix
    sysconfig._CONFIG_VARS = None
    if hasattr(sysconfig, "_CONFIG_VARS_INITIALIZED"):
        sysconfig._CONFIG_VARS_INITIALIZED = False
site.addsitedir(str(VENV / "Lib" / "site-packages"))
sys.path.insert(0, str(ROOT))

if len(sys.argv) < 3 or sys.argv[1] != "-m":
    raise SystemExit("usage: venv_exec.py -m <module> [args...]")
module = sys.argv[2]
sys.argv = [module, *sys.argv[3:]]
runpy.run_module(module, run_name="__main__", alter_sys=True)
