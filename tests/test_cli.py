"""The key options of the command line, without the engine: what they become in the engine's own arguments.
Run: python tests/test_cli.py"""
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ck2 import cli, jobs  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    clip = td / "clip.mp4"
    clip.touch()
    ran = []
    runner = types.SimpleNamespace(cancelled=False, run=lambda argv, cwd, env, line: ran.append(([str(a) for a in argv], env)))
    cli._engine = lambda: types.SimpleNamespace(engine_dir=td, temp_dir=td / "temp")
    cli._clip = lambda path, s, run: jobs.jobs_from_paths([path])[0]

    def engine_args(*options):
        cli.key(cli.parser().parse_args(["key", "--input", str(clip), "--output_dir", str(td / "out"), *options]), runner)
        return ran[-1]

    def after(argv, flag):
        return argv[argv.index(flag) + 1] if flag in argv else None

    argv, env = engine_args()
    assert not {"--hann_chunk", "--low_vram", "--hint_quality", "--carry_hint_quality"} & set(argv)
    assert env["CK2_NO_SHARED_VRAM"] == env["CK2_EMPTY_HINTS"] == "1"
    argv, env = engine_args("--low_vram")
    assert (after(argv, "--hann_chunk"), after(argv, "--hann_stride")) == ("48", "24") and "--low_vram" in argv
    argv, env = engine_args("--window", "1", "--shared_vram")
    assert (after(argv, "--hann_chunk"), after(argv, "--hann_stride")) == ("1", "1") and "--low_vram" not in argv
    assert "CK2_NO_SHARED_VRAM" not in env
    argv, env = engine_args("--hint_first", "m.png", "--hint_quality", "0.6")
    assert Path(after(argv, "--hint_first_frame")).is_absolute()
    assert after(argv, "--hint_quality") == after(argv, "--carry_hint_quality") == "0.600"
    argv, env = engine_args("--hint_video", str(td), "--window", "80", "--low_vram")
    assert after(argv, "--hint_video") == str(td.resolve()) and after(argv, "--hint_quality") == "0.950" and after(argv, "--hann_stride") == "40"
    assert "CK2_EMPTY_HINTS" not in env  # black frames of the user's own hint count
    s = jobs.RunSettings(carry_hint=False, temp_dir=td)
    assert "--no_carry_hint" in jobs.build_args(jobs.jobs_from_paths([clip])[0], s, td)  # without a hint too

# The start-up hook believes the driver about free GPU memory, but never leaves the engine too little to run.
if sys.platform == "win32":
    import os
    import subprocess
    from unittest import mock
    G = 1 << 30
    for driver, shared, says, limit in ((10 * G, False, 10, 9.5 / 16), (1 * G, False, 9, 8.5 / 16), (10 * G, True, 10, None)):
        limits = []
        cuda = types.SimpleNamespace(
            mem_get_info=lambda device=None: (14 * G, 16 * G), is_available=lambda: True, device_count=lambda: 1,
            get_device_properties=lambda device: types.SimpleNamespace(uuid="x"),
            set_per_process_memory_fraction=lambda frac, device: limits.append(frac))
        with (mock.patch.dict(sys.modules, torch=types.SimpleNamespace(cuda=cuda)),
              mock.patch.dict(os.environ, CK2_NO_SHARED_VRAM="0" if shared else "1"),
              mock.patch.object(subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=str(driver >> 20)))):
            exec(jobs.VRAM_HOOK, {})
            free = cuda.mem_get_info()[0]
        assert free == says * G and limits == ([limit] if limit else []), (driver, free, limits)
print("ok")
