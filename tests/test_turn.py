"""One key at a time on the GPU: the second engine waits for the first, whoever started them.
Run: python tests/test_turn.py"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ck2.jobs import TURN_HOOK  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    Path(td, "infer.py").write_text(TURN_HOOK + "import time\nprint('in', time.time() if turn else 0, flush=True)\ntime.sleep(float(sys.argv[1]))\n"
                                    "print('out', time.time(), flush=True)\n", encoding="utf-8")
    env = {**os.environ, "HOME": td, "USERPROFILE": td}
    run = lambda wait: subprocess.Popen([sys.executable, str(Path(td, "infer.py")), wait], stdout=subprocess.PIPE, text=True, env=env)
    a = run("3")
    first = a.stdout.readline()
    b = run("0")
    assert "waiting for another key" in b.stdout.readline()
    t_in = float(b.stdout.readline().split()[1])
    assert t_in >= float(a.stdout.readline().split()[1]) - .05, "both were on the GPU"
    b.communicate(), a.communicate()
    c = run("60")  # killed: the system gives the turn back
    c.stdout.readline()
    c.kill()
    c.communicate()
    t, d = time.time(), run("0")
    d.communicate()
    assert d.returncode == 0 and time.time() - t < 10
print("ok")
