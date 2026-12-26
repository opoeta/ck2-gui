"""New versions: which release counts, what is downloaded, and when it is installed. No internet."""
import hashlib
import io
import json
import os
import sys
import tempfile
import urllib.error
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parents[1]))
from PySide6.QtWidgets import QApplication  # noqa: E402

from ck2 import tools, updater as U  # noqa: E402

td = Path(tempfile.mkdtemp())
tools.data_dir = lambda: td
app = QApplication([])

# ---- versions: a build with a suffix is older than the version itself, and 0.10 is newer than 0.9
seq = ["0.0.0-dev.8", "0.6.4-dev", "0.6.4", "0.7.0", "0.9.9", "0.10.0", "v1.0.0"]
assert sorted(seq[::-1], key=U.order) == seq
for bad in ("", "latest", "1.2", "1.2.3; rm"):
    try:
        U.order(bad)
        raise AssertionError(bad)
    except ValueError:
        pass

# ---- GitHub's answer
sha = "a" * 64
def release(v="9.0.0", **asset):
    a = {"name": U.file_name(v), "browser_download_url": f"{U.FILES}v{v}/{U.file_name(v)}", "digest": "sha256:" + sha} | asset
    return {"tag_name": "v" + v, "body": "## News\n* one\n", "assets": [{"name": "other", "browser_download_url": "x"}, a]}
info = U.read(release())
assert info["version"] == "9.0.0" and info["sha"] == sha and info["notes"].startswith("## News")
assert U.read(release("0.0.1")) is None                                     # older
assert U.read({"tag_name": "v9.0.0", "body": None, "assets": []}) is None   # the file isn't there yet
assert U.read(release(digest=None)) is None                                 # nothing to compare it with
assert U.read(release(browser_download_url="https://github.com/someone/else/releases/download/v9.0.0/x")) is None

def answer(code):
    def open_(*a, **k):
        raise urllib.error.HTTPError(U.API, code, "", {}, io.BytesIO())
    return open_
real = U.urllib.request.urlopen
U.urllib.request.urlopen = answer(404)
assert U.check() is None  # no release yet
U.urllib.request.urlopen = answer(500)
try:
    U.check()
    raise AssertionError("an error is not 'you have the newest'")
except urllib.error.HTTPError:
    pass
U.urllib.request.urlopen = real

# ---- the download: only this repository's, only what GitHub published
body, calls = b"installer", []
good, name = hashlib.sha256(body).hexdigest(), U.file_name("9.0.0")
def download(url, dest, label=""):
    calls.append(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
tools.download = download
for url, n in (("https://evil.example/a", name), (U.FILES + "v9/a", "../a")):
    try:
        U.get(url, n, good)
        raise AssertionError(url)
    except SystemExit:
        pass
assert not calls
U.folder().mkdir()
(U.folder() / "CK2-Setup-8.0.0.exe").write_bytes(b"old")
assert U.get(U.FILES + "v9.0.0/" + name, name, good).read_bytes() == body
assert [p.name for p in U.folder().iterdir()] == [name]
U.get(U.FILES + "v9.0.0/" + name, name, good)
assert len(calls) == 1  # it was there already
try:
    U.get(U.FILES + "v9.0.0/" + name, name, sha)
    raise AssertionError("another checksum")
except SystemExit:
    assert not (U.folder() / name).exists()

# ---- Linux: the new AppImage under the old one's name; if that fails the old one stays
new, old = td / "new", td / "CK2.AppImage"
new.write_bytes(b"new")
old.write_bytes(b"old")
with open(old, "rb") as running:
    if not tools.IS_WIN:
        U.replace_appimage(new, old)
        assert running.read() == b"old"
if tools.IS_WIN:
    U.replace_appimage(new, old)
assert old.read_bytes() == b"new" and not new.exists() and not (td / "CK2.AppImage.new").exists()
try:
    U.replace_appimage(new, old)
    raise AssertionError("nothing to replace it with")
except FileNotFoundError:
    assert old.read_bytes() == b"new" and not (td / "CK2.AppImage.new").exists()

# ---- the panel
from ck2 import update_panel as P  # noqa: E402

class Settings(dict):
    def get(self, k, default=None, typ=None):
        return super().get(k, default)
    set = dict.__setitem__
s, free, told, ran, started = Settings(), [False], [], [], []
P.updater.can_install = lambda: True
P.others = lambda: 0
P.QProcess = type("Q", (), {"startDetached": staticmethod(lambda exe, args: started.append([exe, *args]) or True)})
P.QApplication = type("A", (), {"quit": staticmethod(lambda: started.append("quit"))})
p = P.UpdatePanel(s, lambda: free[0])
p.found.connect(told.append)
p.runner.run = lambda cmds: ran.append(cmds[0].argv)
shown = lambda b: not b.isHidden()
def ended(ok, text=""):
    p._read(text)
    p._ended(ok)
p.daily()
assert ran.pop()[-1] == "update-check" and "update/last" not in s
ended(False, "[error] offline\n\n[exit code 1]\n")
assert not told and "update/last" not in s and shown(p.check_btn)  # quiet, and asked again next time
p.check(True)
ended(False)
assert "internet" in p.state.text.text()
p.check(True)
ended(True, "null\n")
assert "newest" in p.state.text.text() and told == [""]
ran.clear()
p.daily()
assert not ran  # once a day
info |= {"sha": good, "name": name}
p.check()
ended(True, json.dumps(info) + "\n")
assert told[-1] == "9.0.0" and shown(p.go_btn) and shown(p.later_btn) and p.notes.text() == "News\none"
p.later()
assert told[-1] == "" and shown(p.go_btn)
ran.clear()
p.daily()  # the next start, the same day: known, not asked, not told again
assert not ran and told[-1] == "" and shown(p.go_btn)
p.go()
assert ran.pop()[-4:] == ["update-get", info["url"], name, good] and shown(p.stop_btn) and shown(p.bar)
p._read("\rDownloading x: 41% of 150 MB")
assert p.bar.value() == 41 and p.state.text.text().endswith(" 41%")
p.check(True)
assert p._job == "get" and shown(p.bar)  # not in the middle of it
ended(False, "[error] the file that arrived is not the published one\n\n[exit code 1]\n")
assert "not the published one" in p.state.text.text() and shown(p.go_btn) and not started
p.go()
download("", U.folder() / name)
ended(True)
assert not started and not p.go_btn.isEnabled()  # a clip is being keyed
free[0] = True
p._waiting(True)
assert p.go_btn.isEnabled() and not started  # it doesn't restart by itself
P.tools.IS_WIN, P.tools.IS_MAC = True, False
P.others = lambda: 1
p.go()
assert not started and "Another" in p.state.text.text()
P.others = lambda: 0
p.go()
assert started == [[str(U.folder() / name), "/SILENT", "/SP-", "/NORESTART", "/RELAUNCH=1"], "quit"]
started.clear()
P.QProcess.startDetached = staticmethod(lambda exe, args: False)
p.go()
assert not started and "Could not install" in p.state.text.text() and "PYINSTALLER_RESET_ENVIRONMENT" not in os.environ
U.tidy()
assert not list(U.folder().iterdir())
print("ok")
