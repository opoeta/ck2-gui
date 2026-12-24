"""Host plugins without any host: installing into a temporary home, and the two JSON-lines clients
against a stand-in for the app. Run: python tests/test_host_plugins.py"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "plugins" / "shared")]
import ck2_client  # noqa: E402
from ck2 import host_plugins as hp  # noqa: E402

FAKE = '''
import json, sys, threading, time
def say(**k): print(json.dumps(k), flush=True)
stop = threading.Event()
def listen():
    for line in sys.stdin:
        if line.strip() == "cancel": stop.set()
threading.Thread(target=listen, daemon=True).start()
what = sys.argv[1]
say(event="log", text=json.dumps(sys.argv[2:]))
if what == "crash": print("Traceback: boom"); sys.exit(7)
if what == "error": say(event="error", message="no engine"); sys.exit(1)
for i in range(3 if what == "ok" else 100):
    say(event="progress", done=i + 1, total=3)
    if stop.wait(0.1): say(event="error", message="cancelled"); sys.exit(3)
say(event="done", outputs={"alpha": "D:/caf\\u00e9/a.mov"})
'''


def fails(kind, *a, **k):
    try:
        ck2_client.run(*a, **k)
    except kind as e:
        return str(e)
    raise AssertionError(f"{kind.__name__} expected")


def tree(root):
    return {str(f.relative_to(root)): f.read_bytes() for f in root.rglob("*") if f.is_file()}


def test_texts():
    """Every text the plugins show is in ck2_texts.json in every language of the app, with the same {names}."""
    words = json.loads((ROOT / "plugins/shared/ck2_texts.json").read_text(encoding="utf-8"))
    assert set(words) == {f.stem for f in (ROOT / "ck2/lang").glob("*.json")} - {"en"}, sorted(words)
    shown = ["Key the clip in the CorridorKey window, then send it back", "Resolve is reading the clip"]  # progress lines
    for f in (ROOT / "plugins").rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("t", "Failed") \
                    and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                shown.append(node.args[0].value)
    for f in list((ROOT / "plugins").rglob("*.js")) + list((ROOT / "plugins").rglob("*.jsx")):
        for m in re.finditer(r'\bT\(((?:\s*"(?:[^"\\]|\\.)*"\s*\+?)+)', f.read_text(encoding="utf-8")):
            shown.append("".join(json.loads(part) for part in re.findall(r'"(?:[^"\\]|\\.)*"', m[1])))
    names = re.compile(r"\{(\w+)\}")
    assert len(set(shown)) > 60, len(set(shown))
    for lang, table in words.items():
        for text in set(shown):
            assert table.get(text) and sorted(names.findall(text)) == sorted(names.findall(table[text])), (lang, text)
    assert b"\\u00e9" in hp._texts_js(ROOT / "plugins") and hp._texts_js(ROOT / "plugins").isascii()  # ExtendScript


def test_language(td):
    """The plugins speak the app's language (cli.json), and English without it."""
    home = td / "lang"
    (home / ".ck2-gui").mkdir(parents=True)
    old = dict(os.environ)
    os.environ.update(HOME=str(home), USERPROFILE=str(home))
    try:
        for language, want in (("pt_BR", "Cancelar"), ("xx", "Cancel"), (None, "Cancel")):
            (home / ".ck2-gui/cli.json").write_text(json.dumps({"cli": [], "language": language}) if language else "{")
            ck2_client._texts = None
            assert ck2_client.t("Cancel") == want, (language, ck2_client.t("Cancel"))
        (home / ".ck2-gui/cli.json").write_text(json.dumps({"language": "de"}))
        ck2_client._texts = None
        assert ck2_client.t("CorridorKey: key {name}", name="Read1") == "CorridorKey: Read1 keyen"
        assert ck2_client.t("not a known text {x}") == "not a known text {x}"
    finally:
        os.environ.clear()
        os.environ.update(old)
        ck2_client._texts = None


def test_client(fake):
    seen = []
    out = ck2_client.run(["ok", "é &", 3], lambda *a: seen.append(a), argv=fake)
    assert out == {"alpha": "D:/café/a.mov"}
    assert (3, 3) in {s[:2] for s in seen} and json.loads(seen[-1][2]) == ["é &", "3"]
    assert fails(ck2_client.Failed, ["error"], argv=fake).startswith("no engine")
    crash = fails(ck2_client.Failed, ["crash"], argv=fake)
    assert "code 7" in crash and "boom" in crash
    assert seen[0][:2] == (0, 1)  # nothing said yet: an empty bar
    assert ck2_client.percent(1, 4) == 25 and all(0 <= ck2_client.percent(0, 0) <= 100 for _ in range(50))
    t = time.time()
    fails(ck2_client.Cancelled, ["long"], lambda done, total, text: done > 1, argv=fake)
    assert time.time() - t < 5
    fails(ck2_client.Failed, ["ok"], argv=["/no/such/program"])


def test_window_progress(td):
    """How far the app's window is reaches the plugin: empty, unknown, known, empty again."""
    import contextlib
    import io
    import threading
    from ck2 import cli
    note, ended, said = td / "ck2_progress.json", threading.Event(), io.StringIO()
    with contextlib.redirect_stdout(said):
        t = threading.Thread(target=cli._follow, args=(note, ended))
        t.start()
        for p in ({"done": 0, "total": 0, "text": "caf\u00e9", "since": time.time() - 61},
                  {"done": 1, "total": 4, "text": "x", "since": time.time()}, {}):
            note.write_text(json.dumps(p), encoding="utf-8")
            time.sleep(1.2)
        ended.set()
        t.join()
    says = [json.loads(x) for x in said.getvalue().splitlines()]
    assert [(e["done"], e["total"]) for e in says if e["event"] == "progress"] == [(0, 0), (1, 4), (0, 1)], says
    assert [e["text"] for e in says if e["event"] == "log"] == ["caf\u00e9 \u00b7 1:00", "x \u00b7 0:00", cli.WAITING], says


def test_job_script(td, fake):
    """After Effects and Premiere: ck2_job.js writes a script, the script runs the app."""
    node, js, win = shutil.which("node"), json.dumps(str(ROOT / "plugins/shared/ck2_job.js")), os.name == "nt"
    if not node:
        return print("skipped: ck2_job.js needs node")
    d = td / "job é & 100% it's"
    d.mkdir()
    script = d / ("job.cmd" if win else "job.sh")

    def go(what, cancel=False):
        code = (f"const j=require({js});require('fs').writeFileSync({json.dumps(str(script))},"
                f"j.script({json.dumps(win)},{json.dumps(fake)},{json.dumps([what, 'é & 5%', 'C:/x y/'])}))")
        subprocess.run([node, "-e", code], check=True)
        p = subprocess.Popen(["cmd", "/c", ".\\job.cmd"] if win else ["sh", str(script)], cwd=d)
        if cancel:
            time.sleep(1.5)
            (d / "cancel.txt").touch()
        p.wait(20)
        files = [(d / f).read_text(encoding="utf-8") for f in ("events.jsonl", "exit.txt")]
        r = subprocess.run([node, "-e", f"const s=require({js}).state(...{json.dumps(files)});"
                                        "console.log(JSON.stringify(s))"], capture_output=True, check=True)
        return json.loads(r.stdout)
    s = go("ok")
    assert s["outputs"] == {"alpha": "D:/café/a.mov"} and s["done"] == 3 and s["ended"], s
    assert json.loads(s["text"]) == ["é & 5%", "C:/x y/"], s
    code = f"const j=require({js});console.log(j.state('','').total, j.percent({{done:1,total:4}}), j.percent({{total:0}})<=100)"
    assert subprocess.run([node, "-e", code], capture_output=True, check=True).stdout.split() == [b"1", b"25", b"true"]
    assert go("error")["error"] == "no engine"
    assert "code 7" in go("crash")["error"]
    assert go("long", cancel=True)["error"] == "cancelled"
    title = (f"const j=require({js});console.log(j.script(true,['x'],['ui'],'Olá & 100% \"é\"').split('\\r\\n')[5]+'|'+"
             "j.t({pt:{'a {n}':'b {n} {n}'}},'pt','a {n}',{n:2})+'|'+j.t(null,'pt','a {n}',{n:2}))")
    r = subprocess.run([node, "-e", title], capture_output=True, check=True, encoding="utf-8")
    assert r.stdout.strip() == "title Olá   100   é |b 2 2|a 2", r.stdout
    # without JSON, like ExtendScript: reads JSON, never runs code
    code = (f"const src=require('fs').readFileSync({js},'utf8');const f=new Function('JSON','module',src+"
            "';return ck2Parse');const p=f(undefined,undefined);"
            "if(p('{\"a\":[1,-2.5e3,\"x\\\\u00e9\\\\\\\\\"],\"b\":null}').a[2]!=='x\\u00e9\\\\')throw 1;"
            "let bad=0;for(const t of ['process.exit(9)','{\"a\":alert(1)}'])try{p(t)}catch(e){bad++}"
            "if(bad!==2)throw 2")
    subprocess.run([node, "-e", code], check=True)


def test_install(td):
    home = td / "home"
    ae = home / ("Roaming/Adobe/After Effects" if hp.IS_WIN else "Library/Preferences/Adobe/After Effects")
    nuke = home / ".nuke"
    for d in (nuke, ae / "25.4", ae / "26.0"):
        d.mkdir(parents=True)
    os.environ.update(HOME=str(home), USERPROFILE=str(home), APPDATA=str(home / "Roaming"))
    assert Path.home() == home
    hp.find = lambda host: []  # this computer's own programs don't matter

    for text in (None, b"", b"x = 1", b"import nuke\r\nx = 1\r\n", "# é\nx = 1\n\n".encode("latin-1")):
        for name in ("init.py", "menu.py"):
            (nuke / name).unlink(missing_ok=True)
            if text is not None:
                (nuke / name).write_bytes(text)
        before = tree(home)
        for _ in range(2):  # installing again changes nothing
            hp.install("nuke")
            assert hp.installed("nuke") == "current"
            assert (nuke / "init.py").read_bytes().count(hp.START) == 1
        if text is not None:
            assert (nuke / "init.py.ck2-backup").read_bytes() == text
        (nuke / "CorridorKey/ck2_nuke.py").write_text("old")
        assert hp.installed("nuke") == "outdated"
        hp.uninstall("nuke")
        after = tree(home)
        assert after.pop(str(Path(".nuke/CorridorKey/ck2_nuke.py.ck2-backup"))) == b"old"  # an edited file is kept
        assert after == before, (text, after.keys(), before.keys())
        shutil.rmtree(nuke / "CorridorKey")

    (nuke / "init.py").write_bytes(b"a")  # the user goes on editing the file while the plugin is installed
    hp.install("nuke")
    (nuke / "init.py").write_bytes((nuke / "init.py").read_bytes() + b"b\n")
    hp.uninstall("nuke")
    assert (nuke / "init.py").read_bytes() == b"a\nb\n"

    for host in hp.HOSTS:
        if hp._os() not in hp.HOSTS[host]["os"]:
            continue
        mine = None
        if host in ("resolve", "aftereffects"):  # the user has a file with our name
            mine = hp.where(host)[0]
            mine.parent.mkdir(parents=True)
            mine.write_bytes(b"mine")
        before = tree(home)
        for _ in range(2):
            assert hp.install(host)
            assert hp.installed(host) == ("pending" if host == "premiere" else "current")
        assert mine is None or mine.read_bytes() != b"mine"
        hp.uninstall(host)
        assert hp.installed(host) == "" and tree(home) == before, host


def test_still(td):
    """One picture goes to the window as a folder with one EXR and its hint, and comes back as PNG files."""
    from types import SimpleNamespace as NS
    from ck2 import cli
    out, calls = td / "still", []
    (td / "Foto.png").write_bytes(b"picture")
    (td / "h.png").write_bytes(b"hint")

    def window(a, run, clip, out):
        assert (clip.name, a.format, (clip / "AlphaHint/frame.png").read_bytes()) == ("Foto", "exr", b"hint")
        return {"cutout": str(out / "Foto_cutout_exr")}
    real = cli._engine, cli._window
    cli._engine, cli._window = lambda: NS(engine_dir=td), window
    try:
        run = NS(run=lambda args: calls.append([str(x) for x in args[2:]]))
        a = NS(input=td / "Foto.png", output_dir=out, hint=td / "h.png", format="video")
        assert cli.ui(a, run) == {"cutout": str(out / "Foto_cutout.png")}
        assert [c[0] for c in calls] == ["in", "out"] and not list(out.iterdir()), calls  # nothing temporary is left
        a.input = td
        try:
            cli.ui(a, run)
        except cli.Failed:
            return
        raise AssertionError("a hint for a folder")
    finally:
        cli._engine, cli._window = real


def test_resolve_raw(td):
    """A RAW clip is rendered by a stand-in for Resolve, keyed and placed; the project is left as it was."""
    import types
    clips = td / "card"
    clips.mkdir()
    (clips / "A001.R3D").write_bytes(b"raw")

    class Item:
        def __init__(self, start, end, media=None):
            self.s, self.e, self.media, self.enabled = start, end, media, True
        GetStart, GetEnd = (lambda self: self.s), (lambda self: self.e)
        GetMediaPoolItem, GetUniqueId = (lambda self: self.media), (lambda self: id(self))
        GetSourceStartFrame, GetSourceEndFrame = (lambda self: 10), (lambda self: 10 + self.e - self.s)
        GetName = lambda self: "A001"

        def SetClipEnabled(self, on):
            self.enabled = on

    class Media:
        def __init__(self, path):
            self.props = {"File Path": str(path), "Resolution": "7680x4320", "FPS": 23.976}
        GetClipProperty = lambda self, k: self.props[k]
        SetClipProperty = lambda self, k, v: self.props.update({k: v})

    class Timeline:
        def __init__(self):
            self.tracks, self.settings = [[]], {"timelineFrameRate": "23.976"}
        GetTrackCount = lambda self, kind: len(self.tracks)
        GetItemListInTrack = lambda self, kind, t: self.tracks[t - 1]
        AddTrack = lambda self, kind: self.tracks.append([]) or True
        GetSetting = lambda self, k: self.settings[k]
        SetSetting = lambda self, k, v: self.settings.update({k: v}) or True
        GetCurrentVideoItem = lambda self: self.tracks[0][0]
        DeleteClips = lambda self, items: [t.remove(i) for t in self.tracks for i in items if i in t]

    class Project:
        """inclusive: whether endFrame counts, which the documentation doesn't say."""
        def __init__(self, inclusive):
            self.current, self.inclusive, self.temps, self.presets, self.jobs = Timeline(), inclusive, [], [], []
            self.folders = []
        GetCurrentTimeline = lambda self: self.current
        SetCurrentTimeline = lambda self, t: setattr(self, "current", t) or True
        GetMediaPool = lambda self: self
        ImportMedia = lambda self, paths: [Media(p) for p in paths]
        GetRenderCodecs = lambda self, f: {"Avid": "DNxHR444_12"}
        SaveAsNewRenderPreset = lambda self, n: self.presets.append(n) or True
        LoadRenderPreset = lambda self, n: n in self.presets
        DeleteRenderPreset = lambda self, n: self.presets.remove(n)
        DeleteTimelines = lambda self, ts: [self.temps.remove(t) for t in ts]
        SetCurrentRenderMode = lambda self, m: True
        SetCurrentRenderFormatAndCodec = lambda self, f, c: True
        SetRenderSettings = lambda self, s: setattr(self, "render", s) or True
        AddRenderJob = lambda self: self.jobs.append("j") or "j"
        DeleteRenderJob = lambda self, j: self.jobs.remove(j)
        GetRenderJobStatus = lambda self, j: {"CompletionPercentage": 100}

        def CreateEmptyTimeline(self, name):
            self.temps.append(Timeline())
            return self.temps[-1]

        def AppendToTimeline(self, clips):
            c = {"startFrame": 0, "endFrame": 55 - self.inclusive, **clips[0]}
            start = c.get("recordFrame", 0)
            item = Item(start, start + c["endFrame"] - c["startFrame"] + self.inclusive, c["mediaPoolItem"])
            self.current.tracks[c.get("trackIndex", 1) - 1].append(item)
            return [item]

        def AddSubFolder(self, parent, name):
            self.folders.append(name)
            return name

        GetRootFolder = GetCurrentFolder = lambda self: "root"
        SetCurrentFolder = lambda self, f: True
        DeleteFolders = lambda self, fs: [self.folders.remove(f) for f in fs]
        GetMediaStorage = lambda self: self
        AddItemListToMediaPool = lambda self, items: [Media(i["media"]) for i in items]

        def StartRendering(self, jobs):
            self.length = self.current.tracks[0][0].e
            self.size = [self.current.settings["timelineResolution" + k] for k in ("Width", "Height")]
            Path(self.render["TargetDir"], self.render["CustomName"] + ".mov").write_bytes(b"movie")
            return True

        IsRenderingInProgress = lambda self: False
        StopRendering = lambda self: None

    plugin = types.ModuleType("ck2_resolve_test")
    sys.path.insert(0, str(ROOT / "plugins/shared"))
    exec((ROOT / "plugins/resolve/CorridorKey.py").read_text(encoding="utf-8"), plugin.__dict__)

    def app(args, tick):
        source, out = Path(args[args.index("--input") + 1]), Path(args[args.index("--output_dir") + 1])
        assert args[0] == "ui" and source.read_bytes() == b"movie" and source.parent == out
        (out / "cutout.mov").write_bytes(b"keyed")
        return {"cutout": str(out / "cutout.mov")}
    plugin.ck2.run = app
    for inclusive in (0, 1):
        p = Project(inclusive)
        timeline, item = p.current, Item(100, 155, Media(clips / "A001.R3D"))
        timeline.tracks[0].append(item)
        plugin.key(p, types.SimpleNamespace(tick=lambda *a: False, step_back=lambda: None))
        new, = timeline.tracks[1]
        assert (new.s, new.e, p.length, p.size) == (100, 155, 55, ["4096", "2304"]), (new.s, new.e, p.length, p.size)
        assert p.current is timeline and not (p.temps or p.presets or p.jobs or item.enabled)
        out = Path(new.media.props["File Path"]).parent
        assert [f.name for f in out.iterdir()] == ["cutout.mov"] and new.media.props["Alpha mode"] == "Straight"
    p = Project(0)
    p.current.tracks[0].append(Item(0, 9, Media(clips / "A001.R3D")))
    before = tree(clips)
    try:
        plugin.key(p, types.SimpleNamespace(tick=lambda *a: True))
        raise AssertionError("not cancelled")
    except plugin.ck2.Cancelled:
        assert tree(clips) == before and not (p.temps or p.presets or p.jobs)

    # The app itself: the whole clip, from outside Resolve.
    from ck2 import jobs, raw
    (clips / "A001_001.R3D").touch(), (clips / "A001_002.R3D").touch(), (clips / "dng").mkdir()
    for n in range(3):
        (clips / "dng" / f"f{n}.dng").touch()
    assert [c.name for c in raw.clips([clips, clips / "dng"])] == ["A001.R3D", "A001_001.R3D", "dng"]
    assert raw.clips([clips / "dng" / "f1.dng"]) == [clips / "dng"] and not jobs.jobs_from_paths([clips / "A001.R3D"])
    j, stop = raw.job(clips / "A001.R3D"), td / "stop"
    argv = raw.command(j, stop, resolve=True)
    assert Path(argv[2]).is_file() and j.input == clips / "out_A001" / "A001.mov"
    p = Project(0)
    plugin.ck2_resolve.connect = lambda: (p, p)
    stop.touch()
    assert plugin.ck2_resolve.main(*argv[3:]) == 3 and not list(j.input.parent.iterdir())
    stop.unlink()
    assert plugin.ck2_resolve.main(*argv[3:]) == 0 and j.input.read_bytes() == b"movie" and p.length == 55
    assert [f.name for f in j.input.parent.iterdir()] == ["A001.mov"]
    assert not (p.temps or p.presets or p.jobs or p.folders)


for f in (ROOT / "plugins").rglob("*.py"):
    ast.parse(f.read_text(encoding="utf-8"), str(f), feature_version=(3, 7))  # Nuke 13, Flame 2022
with tempfile.TemporaryDirectory() as td:
    td = Path(td).resolve()
    (td / "fake.py").write_text(FAKE, encoding="utf-8")
    fake = [sys.executable, str(td / "fake.py")]
    test_texts()
    test_language(td)
    ck2_client._texts = {}  # English, whatever language the app on this machine is set to
    test_client(fake)
    test_window_progress(td)
    test_job_script(td, fake)
    test_install(td)
    test_still(td)
    test_resolve_raw(td)
print("ok")
