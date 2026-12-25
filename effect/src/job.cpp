#include "job.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <thread>

#include "engine.h"
#include "exr_io.h"
#include "lang.h"

namespace fs = std::filesystem;

namespace ck {

// Runs the engine for a job and records how it ended. Started detached, so it
// keeps going if Resolve is closed. Cancel = create <job>/cancel (or delete the job).
static const char* kRunner = R"PY(import os, shutil, signal, subprocess, sys, time
job, cwd, cmd = sys.argv[1], sys.argv[2], sys.argv[4:]
log = open(os.path.join(job, "engine.log"), "ab", buffering=0)
if os.name == "nt" and not job.isascii():
    # OpenCV in the engine can't open a path with accents (a Windows user name often has one): make them relative.
    cwd, cmd = job, [os.path.relpath(a, job) if a.startswith(job) else a for a in cmd]
tmp = os.environ.get("CK2_JOB_TMP")
def notify(job, ok):
    # Desktop notification if the node asked for one: <job>/notify holds the key's name, then the
    # title and text for "done" and the title and text for "failed" (in the panel's language).
    try:
        with open(os.path.join(job, "notify"), encoding="utf-8") as f:
            t = f.read().splitlines() + [""] * 5
    except OSError:
        return
    try:
        title, body = t[1:3] if ok else t[3:5]
        title = title or "CorridorKey"
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith(("LD_", "QT_", "PYTHON", "DYLD_"))}
        quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "env": env}
        if sys.platform == "darwin":
            q = lambda t: t.replace("\\", "\\\\").replace('"', '\\"')
            subprocess.Popen(["osascript", "-e", 'display notification "%s" with title "%s"' % (q(body), q(title))],
                             start_new_session=True, **quiet)
        elif os.name == "nt":
            env["CK2_TITLE"], env["CK2_BODY"] = title, body
            ps = ("Add-Type -AssemblyName System.Windows.Forms; Add-Type -AssemblyName System.Drawing; "
                  "$n = New-Object System.Windows.Forms.NotifyIcon; "
                  "$n.Icon = [System.Drawing.SystemIcons]::Information; $n.Visible = $true; "
                  "$n.ShowBalloonTip(15000, $env:CK2_TITLE, $env:CK2_BODY, 'Info'); "
                  "Start-Sleep -Seconds 15; $n.Dispose()")
            subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                              "-Command", ps], creationflags=0x08000000, **quiet)
        elif shutil.which("notify-send", path=env.get("PATH")):
            subprocess.Popen(["notify-send", "-a", "CorridorKey", "-i", "dialog-information" if ok else "dialog-error",
                              title, body], start_new_session=True, **quiet)
        elif shutil.which("gdbus", path=env.get("PATH")):
            import json
            subprocess.Popen(["gdbus", "call", "--session", "--dest", "org.freedesktop.Notifications",
                              "--object-path", "/org/freedesktop/Notifications",
                              "--method", "org.freedesktop.Notifications.Notify", "CorridorKey", "0",
                              "dialog-information", json.dumps(title), json.dumps(body), "[]", "{}", "15000"],
                             start_new_session=True, **quiet)
    except Exception as e:
        try:
            log.write(("[plugin] notification failed: %s\n" % e).encode())
        except Exception:
            pass

HOOK = r"""
# CorridorKey: keep PyTorch inside the GPU's own memory (no spill into shared GPU memory).
import os
if os.name == "nt" or os.environ.get("CK2_NO_SHARED_VRAM") == "1":
    try:
        import subprocess
        import torch
        ask = torch.cuda.mem_get_info

        def free_now(device=None):
            # On Windows PyTorch doesn't see the memory other programs hold (Resolve, Nuke...): the driver does.
            free, total = ask(device)
            try:
                gpu = "GPU-%s" % torch.cuda.get_device_properties(device or 0).uuid
                out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10, creationflags=0x08000000).stdout
                # Never below 9 GB (a 24-frame window at 1080p): sharing the GPU is slow, but running out fails the key.
                free = min(free, max(int(out) << 20, 9 << 30))
            except Exception:
                pass  # what PyTorch said
            return free, total
        if os.name == "nt":
            torch.cuda.mem_get_info = free_now  # the engine picks its window size from it too
        if os.environ.get("CK2_NO_SHARED_VRAM") == "1" and torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(i)
                frac = max(0.05, min(0.98, (free - (512 << 20)) / total))
                torch.cuda.set_per_process_memory_fraction(frac, i)
                print("[ck2] shared GPU memory off: GPU %d limited to %.1f of %.1f GB"
                      % (i, frac * total / 2**30, total / 2**30), flush=True)
    except Exception as e:
        print("[ck2] couldn't limit GPU memory: %s" % e, flush=True)

# ---------------------------------------------------------------- CorridorKey: an empty matte is no hint
# The same code as ck2/empty_hints.py of the app.
# The engine gives each window the last one's matte as its hint, and is told to trust it. When nobody is in the
# picture yet that matte is black, and stays black for the rest of the clip after the subject walks in. The model has
# values for this: 0, this frame has no hint, and -1, decide what the subject is.
import os
import sys


def drop_empty(hint, quality):
    '''The trust of each frame (batch, frame), with the empty hints taken out.'''
    some = (hint > 0.5).flatten(2).float().mean(2) > 2e-4  # less than this is noise
    q = quality.where(some.to(quality.device), quality.clamp(max=0))
    return q if (q > 0).any() else q * 0 - 1


def patch_stage1(module):
    forward = module.Stage1.forward

    def with_hints(self, rgb, hint, *args, hint_quality=None, **kw):
        if hint_quality is not None:
            hint_quality = drop_empty(hint, hint_quality)
        return forward(self, rgb, hint, *args, hint_quality=hint_quality, **kw)
    module.Stage1.forward = with_hints


def patch_hints(module):
    try:
        patch_stage1(module)
    except AttributeError as e:  # another version of the engine
        print("[ck2] empty hints stay as they are: %s" % e, flush=True)


# With little GPU memory the engine keys every window first and writes the frames after that: minutes without a word.
def patch_writers(module):
    import time
    said = [time.monotonic()]

    def counting(write_many):
        def with_count(self, frames):
            write_many(self, frames)
            self.ck2_count = getattr(self, "ck2_count", 0) + len(frames)
            if time.monotonic() - said[0] > 2:
                said[0] = time.monotonic()
                print("[ck2] frame %d" % self.ck2_count, flush=True)
        return with_count
    for name in ("ThreadedVideoWriter", "ExrSequenceWriter"):
        writer = getattr(module, name, None)
        if hasattr(writer, "write_many"):
            writer.write_many = counting(writer.write_many)


class PatchFinder:
    '''Patches one of the engine's modules when the engine imports it.'''

    def __init__(self, name, patch):
        self.name, self.patch = name, patch

    def find_spec(self, name, path=None, target=None):
        if name != self.name:
            return None
        import importlib.util
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            self.patch(module)
        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("CK2_EMPTY_HINTS") == "1":
    sys.meta_path.insert(0, PatchFinder("corridorkey.stage1", patch_hints))
sys.meta_path.insert(0, PatchFinder("corridorkey.video_io", patch_writers))
"""
)PY" R"PY(no_shared = os.environ.get("CK2_NO_SHARED_VRAM") == "1"
env = dict(os.environ)
if "--hint_video" not in sys.argv:  # a black frame of the user's hint video means "nobody here"
    env["CK2_EMPTY_HINTS"] = "1"
# Python runs sitecustomize.py from PYTHONPATH before the engine starts
hook = os.path.join(job, "vramhook")
os.makedirs(hook, exist_ok=True)
with open(os.path.join(hook, "sitecustomize.py"), "w") as f:
    f.write(HOOK)
env["PYTHONPATH"] = hook + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
kw = {"creationflags": 0x08000000 | 0x00000200} if os.name == "nt" else {"start_new_session": True}

def beat():  # the plugin takes this job for dead when the file gets old
    try:
        with open(os.path.join(job, "alive"), "w") as f:
            f.write(str(time.time()))
    except OSError:
        pass

def stop_asked():
    return os.path.exists(os.path.join(job, "cancel")) or not os.path.isdir(job)

def wait_turn():
    # One engine at a time: each one counts on all of the GPU's free memory. The system
    # drops the lock when this process ends, however it ends.
    # The app takes the same one (jobs.TURN_HOOK), so a key of the app and one of a plugin wait for each other.
    home = os.path.join(os.path.expanduser("~"), ".ck2-gui")
    try:
        os.makedirs(home, exist_ok=True)
        f = open(os.path.join(home, "engine.lock"), "a+b", buffering=0)
    except OSError:
        f = open(os.path.join(os.path.dirname(job), "engine.lock"), "a+b", buffering=0)
    flag = os.path.join(job, "waiting")
    try:
        while True:
            beat()
            if stop_asked():
                return None
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return f
            except OSError:
                open(flag, "w").close()
                time.sleep(1)
    finally:
        if os.path.exists(flag):
            os.remove(flag)

def run(cmd):
    try:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=env, **kw)
    except OSError as e:
        log.write(("could not start the engine: %s\n" % e).encode())
        return "start"
    cancelled = False
    while p.poll() is None:
        beat()
        if not cancelled and stop_asked():
            cancelled = True
            log.write(b"\n[plugin] cancel requested\n")
            if os.name == "nt":
                # No console to send Ctrl+Break to: end the engine and its children (ffmpeg).
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True,
                               creationflags=0x08000000)
            else:
                try:
                    os.killpg(p.pid, signal.SIGINT)
                except Exception:
                    pass
            t = time.time()
            while p.poll() is None and time.time() - t < 10:
                time.sleep(0.2)
            if p.poll() is None:
                try:
                    if os.name == "nt":
                        p.kill()
                    else:
                        os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
        time.sleep(0.5)
    return "cancelled" if cancelled else str(p.wait())

def log_since(pos):
    try:
        with open(os.path.join(job, "engine.log"), "rb") as f:
            f.seek(pos)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""

def smaller(cmd, text):
    # Out of GPU memory: the same run with Low-VRAM mode and the next smaller window.
    import re
    if "--hann_chunk" in cmd:
        used = int(cmd[cmd.index("--hann_chunk") + 1])
    else:
        m = re.findall(r"hann_chunk=(\d+)", text)
        used = int(m[-1]) if m else None
    if used == 1:
        return None, 0
    chunk = 24 if not used else next((c for c in (80, 48, 24, 8, 1) if c < used), 1)
    out, skip = [], 0
    for a in cmd:
        if skip:
            skip -= 1
        elif a in ("--hann_chunk", "--hann_stride"):
            skip = 1
        elif a != "--low_vram":
            out.append(a)
    return out + ["--hann_chunk", str(chunk), "--hann_stride", str(max(1, chunk // 2)), "--low_vram"], chunk

turn = wait_turn()
code = "cancelled"
while turn and cmd:
    start = os.path.getsize(os.path.join(job, "engine.log"))
    code = run(cmd)
    text = log_since(start).lower()
    if not no_shared or code in ("0", "cancelled", "start") or not any(
            w in text for w in ("out of memory", "outofmemoryerror", "insufficient memory")):
        break
    cmd, chunk = smaller(cmd, text)
    if cmd:
        log.write(("\n[plugin] out of GPU memory: trying again with Low-VRAM mode and a %d-frame window\n"
                   % chunk).encode())
shutil.rmtree(os.path.join(job, "run"), ignore_errors=True)
shutil.rmtree(os.path.join(job, "vramhook"), ignore_errors=True)
if tmp:
    shutil.rmtree(tmp, ignore_errors=True)
if os.path.exists(os.path.join(job, "forget")):  # the node dropped this key while the engine ran
    log.close()
    shutil.rmtree(job, ignore_errors=True)
    sys.exit()
for _ in range(50):  # Windows: the plugin may be reading it right now
    try:
        with open(os.path.join(job, "exitcode.tmp"), "w") as f:
            f.write(code)
        os.replace(os.path.join(job, "exitcode.tmp"), os.path.join(job, "exitcode"))
        break
    except OSError:
        time.sleep(0.1)
if code != "cancelled" and os.path.isdir(job):
    notify(job, code == "0")
show = os.path.join(job, "refresh.py")
if os.path.exists(show):
    try:
        subprocess.run([sys.executable, show], timeout=20, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                       **({"creationflags": 0x08000000} if os.name == "nt" else {}))
    except Exception as e:
        log.write(("[plugin] refresh: %s\n" % e).encode())
)PY";

static const char* kWindowSizes[] = {"", "80", "48", "24", "8", "1"};

// ------------------------------------------------------------------ spec

std::string JobSpec::str() const {
    std::ostringstream o;
    o << "kind=" << kind << "\nstart=" << start << "\ncount=" << count << "\nlinear=" << linear << "\nhint=" << hint
      << "\nhint_first_only=" << hintFirstOnly << "\nlow_vram=" << lowVram << "\nshared_vram=" << sharedVram << "\nwindow=" << window << "\ndespill=" << despill
      << "\nhint_quality=" << hintQ << "\nfps=" << fps << "\n";
    return o.str();
}

JobSpec JobSpec::parse(const std::string& s) {
    JobSpec j;
    std::istringstream in(s);
    std::string line;
    while (std::getline(in, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        try {
            if (k == "kind") j.kind = v;
            else if (k == "start") j.start = std::stoi(v);
            else if (k == "count") j.count = std::stoi(v);
            else if (k == "linear") j.linear = v == "1";
            else if (k == "hint") j.hint = v == "1";
            else if (k == "low_vram") j.lowVram = v == "1";
            else if (k == "shared_vram") j.sharedVram = v != "0";
            else if (k == "hint_first_only") j.hintFirstOnly = v == "1";
            else if (k == "window") j.window = std::stoi(v);
            else if (k == "despill") j.despill = std::stod(v);
            else if (k == "hint_quality") j.hintQ = std::stod(v);
            else if (k == "fps") j.fps = std::stod(v);
        } catch (...) {
        }
    }
    return j;
}

// ------------------------------------------------------------------ paths

static std::string jobDir(const std::string& c, const std::string& id) { return joinPath(c, id); }

static std::string numbered(const char* stem, int idx) {
    char b[64];
    std::snprintf(b, sizeof(b), "%s_%06d.exr", stem, idx);
    return b;
}

std::string outFramePath(const std::string& c, const std::string& id, const char* kind, int outIdx) {
    std::string sub = std::string("out/src_") + kind + "_exr";
    return joinPath(joinPath(jobDir(c, id), sub), numbered(kind, outIdx));
}

// ------------------------------------------------------------------ in-memory state

struct JobMem {
    std::mutex mu;
    bool loaded = false;
    JobSpec spec;
    std::set<int> done, inflight;
    bool haveInfo = false;
    int w = 0, h = 0, x1 = 0, y1 = 0;
    bool haveStatus = false;
    JobStatus status;
    std::chrono::steady_clock::time_point statusAt;
    int lastSeen = -1;        // last frame the host rendered while capturing
    bool autoStart = false;   // playback looped: start once the queued frames are written
    int writeErrors = 0;
    std::string note;         // why a frame wasn't taken, for the Status line
};

static void startCaptured(const std::string& c, const std::string& id);
static void failJob(const std::string& dir, const std::string& msg);
static double fileAgeSeconds(const std::string& p);
// runner.py touches <job>/alive every half second.
static bool runnerGone(const std::string& dir) {
    return std::min(fileAgeSeconds(joinPath(dir, "launched")), fileAgeSeconds(joinPath(dir, "alive"))) > 60;
}

struct JobTable {
    std::mutex mu;
    std::map<std::string, std::shared_ptr<JobMem>> jobs;
};
static JobTable& J() {
    static JobTable* t = new JobTable;  // never destroyed (see WriterQueue)
    return *t;
}

static std::shared_ptr<JobMem> jobMem(const std::string& c, const std::string& id) {
    std::lock_guard<std::mutex> lock(J().mu);
    auto& p = J().jobs[c + "|" + id];
    if (!p) p = std::make_shared<JobMem>();
    return p;
}

static void loadLocked(JobMem& m, const std::string& dir) {
    if (m.loaded) return;
    std::string s;
    if (!readText(joinPath(dir, "job.txt"), s)) return;  // not created (yet)
    m.spec = JobSpec::parse(s);
    if (readText(joinPath(dir, "info.txt"), s)) {
        std::istringstream in(s);
        if (in >> m.w >> m.h >> m.x1 >> m.y1) m.haveInfo = true;
    }
    std::error_code ec;
    static const std::regex re("frame_(\\d+)\\.exr");
    for (auto& e : fs::directory_iterator(fsPath(joinPath(dir, "src")), ec)) {
        std::smatch mm;
        std::string n = e.path().filename().u8string();
        if (std::regex_match(n, mm, re)) m.done.insert(std::stoi(mm[1]));
    }
    m.loaded = true;
}

bool createJob(const std::string& c, const std::string& id, const JobSpec& spec, std::string* err) {
    std::string dir = jobDir(c, id);
    if (!makeDirs(joinPath(dir, "src")) || (spec.hint && !makeDirs(joinPath(dir, "hint")))) {
        if (err) *err = trf("Couldn't create {path}", {{"path", dir}});
        return false;
    }
    if (!writeTextAtomic(joinPath(dir, "job.txt"), spec.str())) {
        if (err) *err = trf("Couldn't write to {path}", {{"path", dir}});
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ writer threads

struct WriteTask {
    std::string cache, id;
    int idx = 0, w = 0, h = 0;
    std::vector<float> rgb, hint;
    size_t bytes() const { return (rgb.size() + hint.size()) * sizeof(float); }
};

// Heap-allocated and never destroyed: at process exit nothing waits on a
// half-destroyed mutex/condition variable (that can hang the host's quit).
struct WriterQueue {
    std::mutex mu;
    std::condition_variable cv, idle;
    std::deque<WriteTask> tasks;
    size_t bytes = 0;
    int busy = 0, workers = 0;
};
static WriterQueue& Q() {
    static WriterQueue* q = new WriterQueue;
    return *q;
}
static const size_t kMaxQueueBytes = 768u << 20;

// Capturing stops before the cache's disk is really full (frames are uncompressed: ~12 MB each in HD).
static uintmax_t minFreeBytes() {
    static const std::string mb = getEnv("CK2_OFX_MIN_FREE_MB");  // for tests
    return (uintmax_t)(mb.empty() ? 1024 : std::atoll(mb.c_str())) << 20;
}

static void writerLoop() {
    WriterQueue& q = Q();
    for (;;) {
        WriteTask t;
        {
            std::unique_lock<std::mutex> lock(q.mu);
            // Idle threads end after a few seconds, so none are left when the
            // host unloads the plugin or quits.
            if (!q.cv.wait_for(lock, std::chrono::seconds(3), [&] { return !q.tasks.empty(); })) {
                --q.workers;
                q.idle.notify_all();
                return;
            }
            t = std::move(q.tasks.front());
            q.tasks.pop_front();
            q.bytes -= t.bytes();
            ++q.busy;
        }
        std::string dir = jobDir(t.cache, t.id);
        std::string err;
        bool ok = true;
        if (!t.hint.empty()) {
            std::string hp = joinPath(joinPath(dir, "hint"), numbered("hint", t.idx));
            ok = writeExr(hp + ".tmp.exr", t.hint.data(), t.w, t.h, 1, &err, false);
            std::error_code ec;
            if (ok) fs::rename(fsPath(hp + ".tmp.exr"), fsPath(hp), ec);
        }
        std::string fp = joinPath(joinPath(dir, "src"), numbered("frame", t.idx));
        // Temp name doesn't match frame_NNNNNN.exr, so a half-written file is never used.
        ok = ok && writeExr(fp + ".tmp.exr", t.rgb.data(), t.w, t.h, 3, &err, false);
        std::error_code ec;
        if (ok) fs::rename(fsPath(fp + ".tmp.exr"), fsPath(fp), ec);
        ok = ok && !ec;
        if (!ok) fs::remove(fsPath(fp + ".tmp.exr"), ec);
        const fs::space_info disk = fs::space(fsPath(dir), ec);
        const bool full = !ec && disk.available < minFreeBytes();

        auto m = jobMem(t.cache, t.id);
        bool complete = false, looped = false;
        {
            std::lock_guard<std::mutex> lock(m->mu);
            m->inflight.erase(t.idx);
            if (ok) m->done.insert(t.idx);
            else ++m->writeErrors;
            m->haveStatus = false;
            // A failed frame is captured again by the next render; give up when it keeps failing.
            if ((full || m->writeErrors >= 3) && !fileExists(joinPath(dir, "launched")) &&
                !fileExists(joinPath(dir, "exitcode")) && fileExists(dir))
                failJob(dir, full ? trf("The disk with the plugin's cache is almost full ({path}). Free some space, or "
                                        "press 'Delete key…' on keys you don't need.", {{"path", t.cache}})
                                  : trf("Couldn't save the captured frames in {path}: {error}",
                                        {{"path", dir}, {"error", err.empty() ? "?" : err}}));
            complete = ok && !fileExists(joinPath(dir, "exitcode")) && m->spec.count > 0 && (int)m->done.size() >= m->spec.count &&
                       (m->spec.kind != "roto" || fileExists(joinPath(dir, "want_track")));
            if (m->autoStart && m->inflight.empty() && !complete) {
                m->autoStart = false;
                looped = true;
            }
        }
        if (complete) launchJob(t.cache, t.id, false, nullptr);
        else if (looped) startCaptured(t.cache, t.id);
        {
            std::lock_guard<std::mutex> lock(q.mu);
            --q.busy;
        }
        q.idle.notify_all();
    }
}

// Call with q.mu held.
static void startWritersLocked(WriterQueue& q) {
    int want = (int)std::clamp(std::thread::hardware_concurrency() / 2, 2u, 4u);
    want = std::min(want, (int)q.tasks.size() + q.busy);
    while (q.workers < want) {
        ++q.workers;
        std::thread(writerLoop).detach();
    }
}

void waitForWrites() {
    WriterQueue& q = Q();
    std::unique_lock<std::mutex> lock(q.mu);
    q.idle.wait(lock, [&] { return q.tasks.empty() && q.busy == 0; });
}

bool captureQueueFull() {
    WriterQueue& q = Q();
    std::lock_guard<std::mutex> lock(q.mu);
    return q.bytes > kMaxQueueBytes / 2;
}

bool frameCaptured(const std::string& c, const std::string& id, int idx) {
    auto m = jobMem(c, id);
    std::lock_guard<std::mutex> lock(m->mu);
    loadLocked(*m, jobDir(c, id));
    return m->done.count(idx) || m->inflight.count(idx);
}

bool captureFrame(const std::string& c, const std::string& id, int idx, std::vector<float>&& rgb, int w,
                  int h, int x1, int y1, std::vector<float>&& hint) {
    std::string dir = jobDir(c, id);
    auto m = jobMem(c, id);
    {
        std::lock_guard<std::mutex> lock(m->mu);
        loadLocked(*m, dir);
        if (!m->loaded || idx < 0 || idx >= m->spec.count) return false;
        if (m->done.count(idx) || m->inflight.count(idx)) return true;
        if (fileExists(joinPath(dir, "launched")) || fileExists(joinPath(dir, "exitcode"))) return false;
        if (!m->haveInfo) {
            std::ostringstream o;
            o << w << " " << h << " " << x1 << " " << y1 << "\n";
            writeTextAtomic(joinPath(dir, "info.txt"), o.str());
            m->w = w; m->h = h; m->x1 = x1; m->y1 = y1;
            m->haveInfo = true;
        } else if (w != m->w || h != m->h) {
            m->note = trf("Frame {n} is {w}×{h}, but the first one was {w0}×{h0}: all frames need the same size "
                          "(in Nuke, put a Crop or Reformat before this node).",
                          {{"n", std::to_string(m->spec.start + idx)}, {"w", std::to_string(w)},
                           {"h", std::to_string(h)}, {"w0", std::to_string(m->w)}, {"h0", std::to_string(m->h)}});
            m->haveStatus = false;
            return false;
        }
        m->inflight.insert(idx);
    }
    WriteTask t;
    t.cache = c; t.id = id; t.idx = idx; t.w = w; t.h = h;
    t.rgb = std::move(rgb);
    if (m->spec.hint && hint.size() == (size_t)w * h) t.hint = std::move(hint);
    WriterQueue& q = Q();
    {
        std::lock_guard<std::mutex> lock(q.mu);
        if (q.bytes + t.bytes() > kMaxQueueBytes) {  // writers behind: drop, next pass gets it
            std::lock_guard<std::mutex> l2(m->mu);
            m->inflight.erase(idx);
            return false;
        }
        q.bytes += t.bytes();
        q.tasks.push_back(std::move(t));
        startWritersLocked(q);
    }
    q.cv.notify_one();
    return true;
}

// ------------------------------------------------------------------ playback loop detection

static const int kMinLoopRun = 8;

// Start a job on the frames captured so far (playback looped / button).
static void startCaptured(const std::string& c, const std::string& id) {
    std::string err;
    auto m = jobMem(c, id);
    std::string kind;
    {
        std::lock_guard<std::mutex> lock(m->mu);
        kind = m->spec.kind;
    }
    bool ok = kind == "roto" ? requestTrack(c, id, &err) == TrackStart::Started : launchJob(c, id, true, &err);
    if (!ok)
        std::ofstream(fsPath(joinPath(joinPath(c, id), "engine.log")), std::ios::app)
            << "[plugin] couldn't start after the playback loop: " << err << "\n";
}

bool notePlayback(const std::string& c, const std::string& id, int idx) {
    std::string dir = jobDir(c, id);
    auto m = jobMem(c, id);
    bool startNow = false;
    {
        std::lock_guard<std::mutex> lock(m->mu);
        loadLocked(*m, dir);
        int prev = m->lastSeen;
        m->lastSeen = idx;
        if (!m->loaded || prev < 0 || idx >= prev - 1) return false;  // not a jump back
        if (m->spec.kind == "roto" && !fileExists(joinPath(dir, "want_track"))) return false;
        if (fileExists(joinPath(dir, "launched")) || fileExists(joinPath(dir, "exitcode"))) return false;
        auto have = [&](int i) { return m->done.count(i) || m->inflight.count(i); };
        if (!have(prev) || !have(idx)) return false;
        int a = prev;
        while (have(a - 1)) --a;
        // Jumped from the end of an unbroken run back to its first frame = playback looped.
        if (idx != a || have(prev + 1) || prev - a + 1 < kMinLoopRun) return false;
        std::ofstream(fsPath(joinPath(dir, "engine.log")), std::ios::app)
            << "[plugin] playback looped back to frame " << a << " after frame " << prev
            << ": starting with the " << (prev - a + 1) << " captured frames\n";
        if (m->inflight.empty()) startNow = true;
        else m->autoStart = true;  // the last frames are still being written
        m->haveStatus = false;
    }
    if (startNow) startCaptured(c, id);
    return true;
}

// ------------------------------------------------------------------ launch

bool startRotoTrackLocked(const std::string& root, const std::string& id, const std::string& dir, int first,
                          int count, std::string* err);

static void failJob(const std::string& dir, const std::string& msg) {
    std::ofstream(fsPath(joinPath(dir, "engine.log")), std::ios::app) << "[plugin] " << msg << "\n";
    writeTextAtomic(joinPath(dir, "exitcode"), "plugin");
}

bool launchJob(const std::string& c, const std::string& id, bool partialOk, std::string* err) {
    std::string dir = jobDir(c, id);
    auto m = jobMem(c, id);
    std::lock_guard<std::mutex> lock(m->mu);
    loadLocked(*m, dir);
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (!m->loaded) return fail(tr("This key was deleted. Press 'Key clip' again."));
    if (fileExists(joinPath(dir, "launched"))) return true;
    if (fileExists(joinPath(dir, "exitcode"))) return fail(tr("This key already ended. Press 'Key clip' again."));
    if (!partialOk && (int)m->done.size() < m->spec.count) return fail(tr("Not all frames are captured yet."));
    if (m->spec.kind == "roto") {
        if ((int)m->done.size() < m->spec.count) return fail(tr("Play the whole clip once first."));
        bool ok = startRotoTrackLocked(c, id, dir, 0, m->spec.count, err);
        m->haveStatus = false;
        return ok;
    }

    // Longest unbroken run of captured frames (the whole clip when everything is there).
    int bestFirst = 0, bestN = 0, runFirst = 0, runN = 0, prev = -2;
    for (int i : m->done) {
        if (i == prev + 1) ++runN;
        else { runFirst = i; runN = 1; }
        if (runN > bestN) { bestN = runN; bestFirst = runFirst; }
        prev = i;
    }
    if (bestN < 1) return fail(trf("No frames captured yet: play the clip in {host} first."));

    EngineConfig cfg = loadConfig();
    if (!cfg.ok) {
        failJob(dir, cfg.error);
        m->haveStatus = false;
        return fail(cfg.error);
    }

    // Move the frames into run/ numbered from 0, as the engine expects.
    std::string runSrc = joinPath(dir, "run/src"), runHint = joinPath(dir, "run/hint");
    makeDirs(runSrc);
    bool useHint = m->spec.hint;
    const int hintNeeded = m->spec.hintFirstOnly ? 1 : bestN;
    for (int i = 0; i < hintNeeded && useHint; ++i)
        useHint = fileExists(joinPath(joinPath(dir, "hint"), numbered("hint", bestFirst + i)));
    if (useHint) makeDirs(runHint);
    for (int i = 0; i < bestN; ++i) {
        std::error_code ec;
        fs::rename(fsPath(joinPath(joinPath(dir, "src"), numbered("frame", bestFirst + i))),
                   fsPath(joinPath(runSrc, numbered("frame", i))), ec);
        if (ec) {
            std::string msg = trf("Couldn't prepare frame {n}.", {{"n", std::to_string(m->spec.start + bestFirst + i)}});
            failJob(dir, msg);
            m->haveStatus = false;
            return fail(msg);
        }
        if (useHint && i < hintNeeded)
            fs::rename(fsPath(joinPath(joinPath(dir, "hint"), numbered("hint", bestFirst + i))),
                       fsPath(joinPath(runHint, numbered("hint", i))), ec);
    }
    m->done.clear();
    std::error_code ec;
    fs::remove_all(fsPath(joinPath(dir, "src")), ec);
    fs::remove_all(fsPath(joinPath(dir, "hint")), ec);
    makeDirs(joinPath(dir, "out"));
    // A folder of its own: the engine names its temp files after the input folder, always "src".
    const std::string tmp = joinPath(cfg.tempDir, id);
    makeDirs(tmp);

    std::string runner = joinPath(dir, "runner.py");
    writeTextAtomic(runner, kRunner);

    const JobSpec& s = m->spec;
    std::vector<std::string> argv = {cfg.python, runner, dir, cfg.engine, "--", cfg.python};
    if (cfg.backend == "mps") argv.insert(argv.end(), {cfg.wrapper, cfg.engine, "infer"});
    else argv.push_back(joinPath(cfg.engine, "infer.py"));
    char num[64];
    std::snprintf(num, sizeof(num), "%.3f", s.despill);
    std::string despill = num;
    std::snprintf(num, sizeof(num), "%g", s.fps > 0 ? s.fps : 24.0);
    std::string fps = num;
    argv.insert(argv.end(), {"--input", runSrc, "--output_dir", joinPath(dir, "out"), "--outputs", "fg",
                             "cutout", "--output_format", "exr", "--exr_dtype", "half",
                             "--despill_strength", despill, "--frame_dir_fps", fps, "--temp_dir", tmp});
    if (!cfg.ffmpeg.empty() && fileExists(cfg.ffmpeg)) argv.insert(argv.end(), {"--ffmpeg_bin", cfg.ffmpeg});
    if (s.linear) argv.push_back("--frame_dir_linear");
    if (useHint) {
        std::snprintf(num, sizeof(num), "%.3f", s.hintQ);
        if (s.hintFirstOnly)
            argv.insert(argv.end(), {"--hint_first_frame", joinPath(runHint, numbered("hint", 0)),
                                     "--hint_quality", num, "--carry_hint_quality", num});
        else
            argv.insert(argv.end(), {"--hint_video", runHint, "--hint_quality", num});
    }
    if (s.window > 0 && s.window < 6) {
        int ch = std::atoi(kWindowSizes[s.window]);
        argv.insert(argv.end(), {"--hann_chunk", std::to_string(ch), "--hann_stride",
                                 std::to_string(std::max(1, ch / 2))});
        if (s.lowVram) argv.push_back("--low_vram");
    }
    std::map<std::string, std::string> env = {
        {"TMPDIR", tmp}, {"TEMP", tmp}, {"TMP", tmp}, {"CK2_JOB_TMP", tmp}, {"PYTHONUNBUFFERED", "1"},
        {"PYTHONIOENCODING", "utf-8:backslashreplace"},  // engine.log lines are shown in the panel
        {"HF_HUB_OFFLINE", "1"},
        {"TRANSFORMERS_OFFLINE", "1"}, {"PYTORCH_ENABLE_MPS_FALLBACK", "1"},
        {"PATH", enginePath(cfg)}};
    if (!s.sharedVram) env["CK2_NO_SHARED_VRAM"] = "1";  // runner.py: limit + retries on out of memory

    {
        std::ofstream log(fsPath(joinPath(dir, "engine.log")), std::ios::app);
        log << "[plugin] keying frames " << (s.start + bestFirst) << ".." << (s.start + bestFirst + bestN - 1)
            << (useHint ? (s.hintFirstOnly ? " with first-frame hint" : " with hint") : "") << "\n[plugin]";
        for (size_t i = 5; i < argv.size(); ++i) log << " " << argv[i];
        log << "\n";
    }
    writeTextAtomic(joinPath(dir, "launched"), std::to_string(bestFirst) + " " + std::to_string(bestN) + "\n");
    std::string spawnErr;
    if (!spawnDetached(argv, env, cfg.engine, &spawnErr)) {
        failJob(dir, spawnErr);
        m->haveStatus = false;
        return fail(spawnErr);
    }
    m->haveStatus = false;
    return true;
}

void cancelJob(const std::string& c, const std::string& id) {
    std::string dir = jobDir(c, id);
    if (!fileExists(dir)) return;
    writeTextAtomic(joinPath(dir, "cancel"), "1");
    // Not handed to the engine yet: it ends right here.
    if (!fileExists(joinPath(dir, "launched")) && !fileExists(joinPath(dir, "exitcode")))
        writeTextAtomic(joinPath(dir, "exitcode"), "cancelled");
    auto m = jobMem(c, id);
    std::lock_guard<std::mutex> lock(m->mu);
    m->haveStatus = false;
}

void forgetJob(const std::string& c, const std::string& id) {
    if (id.empty()) return;
    cancelJob(c, id);
    std::string dir = jobDir(c, id);
    // The engine still runs: runner.py deletes the folder once it has stopped. (Deleting it here
    // would take the cancel file away before runner.py sees it: Windows keeps the open engine.log.)
    if (fileExists(joinPath(dir, "runner.py")) && !fileExists(joinPath(dir, "exitcode")) && !runnerGone(dir))
        writeTextAtomic(joinPath(dir, "forget"), "1");
    else
        removeTree(dir);
    std::lock_guard<std::mutex> lock(J().mu);
    J().jobs.erase(c + "|" + id);
}

// ------------------------------------------------------------------ status

static std::string tailOf(const std::string& path, size_t bytes = 16384) {
    std::ifstream f(fsPath(path), std::ios::binary);
    if (!f) return "";
    f.seekg(0, std::ios::end);
    std::streamoff size = f.tellg();
    std::streamoff from = size > (std::streamoff)bytes ? size - (std::streamoff)bytes : 0;
    f.seekg(from);
    std::string s((size_t)(size - from), '\0');
    f.read(&s[0], (std::streamsize)s.size());
    return s;
}

static std::string lastUsefulLine(const std::string& log) {
    std::istringstream in(log);
    std::string line, last, err;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        last = line;
        if (line.find("Error") != std::string::npos || line.find("error") != std::string::npos ||
            line.find("[plugin]") == 0)
            err = line;
    }
    if (!err.empty()) last = err;
    if (last.rfind("[plugin] ", 0) == 0) last.erase(0, 9);
    return validUtf8(last);
}

std::string amount(const JobStatus& st) {
    if (!st.busy) return std::to_string((int)std::lround(st.progress * 100)) + "%";
    const std::string s = std::to_string(st.elapsed % 60);
    return std::to_string(st.elapsed / 60) + ":" + (s.size() < 2 ? "0" : "") + s;
}

double barValue(const JobStatus& st) { return st.busy ? 2 + st.elapsed / 5 % 6 / 6.0 : st.progress; }

std::string textBar(double value, const std::string& number) {
    const int cells = 8, block = (int)std::lround((value - 2) * cells);
    std::string out;
    for (int i = 0; i < cells; ++i)
        out += (value < 2 ? i < (int)std::lround(value * cells) : i >= block && i < block + 2) ? "\u2588" : "\u2591";
    return out + " " + number + "  ";
}

JobStatus jobStatus(const std::string& c, const std::string& id, bool fresh) {
    std::string dir = jobDir(c, id);
    auto m = jobMem(c, id);
    std::lock_guard<std::mutex> lock(m->mu);
    auto now = std::chrono::steady_clock::now();
    if (!fresh && m->haveStatus && now - m->statusAt < std::chrono::milliseconds(500)) return m->status;

    JobStatus st;
    st.logPath = joinPath(dir, "engine.log");
    loadLocked(*m, dir);
    if (!m->loaded) {
        m->status = st;  // Missing
        m->haveStatus = true;
        m->statusAt = now;
        return st;
    }
    st.count = m->spec.count;
    st.w = m->w; st.h = m->h; st.x1 = m->x1; st.y1 = m->y1;
    std::string launched, code;
    if (readText(joinPath(dir, "launched"), launched)) {
        std::istringstream in(launched);
        in >> st.keyedFirst >> st.keyedCount;
    }
    if (readText(joinPath(dir, "exitcode"), code)) {
        while (!code.empty() && (code.back() == '\n' || code.back() == '\r')) code.pop_back();
        bool produced = m->spec.kind == "roto" ? fileExists(trackMaskPath(c, id, st.keyedFirst))
                                               : fileExists(outFramePath(c, id, "cutout", 0));
        if (code == "0" && produced) {
            st.state = JobState::Done;
        } else if (code == "cancelled") {
            st.state = JobState::Cancelled;
        } else {
            st.state = JobState::Failed;
            st.message = code == "0" ? tr("The engine finished without writing any frames.")
                                     : lastUsefulLine(tailOf(st.logPath));
            if (st.message.empty()) st.message = trf("Engine exit code {n}", {{"n", code}});
        }
    } else if (!launched.empty() && m->spec.kind != "roto" &&
               runnerGone(dir)) {
        st.state = JobState::Failed;  // nothing will write how it ended any more
        st.message = tr("The engine stopped halfway (was the computer turned off?). Press 'Key clip' to start again.");
    } else if (!launched.empty()) {
        st.state = JobState::Keying;
        st.waiting = fileExists(joinPath(dir, "waiting"));
        st.cancelling = fileExists(joinPath(dir, "cancel"));
        std::string t = tailOf(st.logPath, 65536);  // from the first window on, also in a long clip
        size_t mark = t.rfind("[plugin]");  // only this run's progress (a re-track appends)
        if (mark != std::string::npos) t = t.substr(mark);
        static const std::regex re("window (\\d+)/(\\d+)");
        double p = 0.0;
        // Little GPU memory: all windows first, then all frames. The two halves take about as long.
        const std::string two = "frozen VFM prepass: T=", wrote = "[ck2] frame ";
        const size_t at = t.rfind(two), w = t.rfind(wrote);
        const double frames = at == std::string::npos ? 0 : std::atof(t.c_str() + at + two.size());
        bool keyed = false;
        st.busy = !st.waiting && !st.cancelling;
        st.elapsed = std::max(0, (int)fileAgeSeconds(joinPath(dir, "launched"))) / 5 * 5;
        for (std::sregex_iterator it(t.begin(), t.end(), re), end; it != end; ++it) {
            double i = std::stod((*it)[1]), n = std::max(1.0, std::stod((*it)[2]));
            keyed = i == n;
            if (n < 2) continue;
            p = frames > 0 ? i / n / 2 : (i - 0.5) / n;
            st.busy = false;
        }
        if (frames > 0 && keyed && w != std::string::npos) {
            p = 0.5 + 0.5 * std::atof(t.c_str() + w + wrote.size()) / frames;
            st.busy = false;
        }
        st.progress = std::clamp(p, 0.0, 0.99);
        st.message = lastUsefulLine(t);
    } else {
        st.state = JobState::Capturing;
        st.captured = (int)m->done.size();
        st.message = m->note;
    }
    m->status = st;
    m->haveStatus = true;
    m->statusAt = now;
    return st;
}

// ------------------------------------------------------------------ roto

std::string rotoRoot(const std::string& c) { return joinPath(c, "roto"); }
std::string matteRoot(const std::string& c) { return joinPath(c, "rotomatte"); }
bool isMatteRoot(const std::string& root) { return fsPath(root).filename() == "rotomatte"; }
std::string rotoEnvPython(const EngineConfig& cfg) {
#ifdef _WIN32
    std::string p = joinPath(joinPath(joinPath(cfg.engine, "roto-env"), "Scripts"), "python.exe");
#else
    std::string p = joinPath(joinPath(joinPath(cfg.engine, "roto-env"), "bin"), "python");
#endif
    return fileExists(p) ? p : "";
}
static const char* kNoRotoEnv =
    "The Roto models aren't installed. Install them in the CorridorKey app, or run the plugin's installer "
    "with --roto (Windows: -Roto), plus --matanyone for hair.";
// Roto jobs use rotoRoot(cache) as their "cache" for the shared job functions.
std::string previewMaskPath(const std::string& c, const std::string& id, int idx) {
    return joinPath(joinPath(joinPath(c, id), "preview"), numbered("mask", idx));
}
std::string trackMaskPath(const std::string& c, const std::string& id, int idx) {
    return joinPath(joinPath(joinPath(c, id), "masks"), numbered("mask", idx));
}

static long long nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

static double fileAgeSeconds(const std::string& p) {
    std::error_code ec;
    auto t = fs::last_write_time(fsPath(p), ec);
    if (ec) return 1e9;
    auto now = decltype(t)::clock::now();
    return std::chrono::duration<double>(now - t).count();
}

bool ensureRotoDaemon(const std::string& root, std::string* err) {
    // root = rotoRoot(cache). Alive if its heartbeat is fresh.
    if (fileAgeSeconds(joinPath(root, "daemon.alive")) < 10) return true;
    // Just started one? (loading torch takes a while before the first heartbeat)
    if (fileAgeSeconds(joinPath(root, "daemon.starting")) < 60) return true;
    EngineConfig cfg = loadConfig();
    if (!cfg.ok) {
        if (err) *err = cfg.error;
        return false;
    }
    if (!fileExists(cfg.rotoScript)) {
        if (err) *err = trf("{file} not found next to {path}. Install the plugin again.", {{"file", "roto_daemon.py"}, {"path", cfg.path}});
        return false;
    }
    std::string py = cfg.python;
    if (isMatteRoot(root)) {  // Roto node: SAM 3 / MatAnyone 2 live in their own environment
        py = rotoEnvPython(cfg);
        if (py.empty()) {
            if (err) *err = tr(kNoRotoEnv);
            return false;
        }
    }
    makeDirs(root);
    writeTextAtomic(joinPath(root, "daemon.starting"), std::to_string(nowMs()));
    std::vector<std::string> argv = {py, cfg.rotoScript, root, cfg.samModel};
    std::map<std::string, std::string> env = {{"PYTHONUNBUFFERED", "1"}, {"PYTORCH_ENABLE_MPS_FALLBACK", "1"},
                                              {"PATH", enginePath(cfg)}};
    if (!cfg.hfToken.empty()) env["HF_TOKEN"] = cfg.hfToken;
    return spawnDetached(argv, env, root, err);
}

std::string previewDir(const std::string& root, const std::string& id) {
    return joinPath(joinPath(root, id), "preview");
}

bool pickerOpen(const std::string& root, const std::string& id) {
    return fileAgeSeconds(joinPath(joinPath(root, id), "picker.open")) < 6;
}

bool openPicker(const std::string& root, const std::string& id, int idx, const std::string& model,
                std::string* err) {
    if (pickerOpen(root, id)) return true;  // already open (it stays on top)
    EngineConfig cfg = loadConfig();
    if (!cfg.ok) {
        if (err) *err = cfg.error;
        return false;
    }
    if (!fileExists(cfg.pickerScript)) {
        if (err) *err = trf("{file} not found next to {path}. Install the plugin again.", {{"file", "roto_picker.py"}, {"path", cfg.path}});
        return false;
    }
    if (!ensureRotoDaemon(root, err)) return false;  // start loading SAM right away
    std::string dir = joinPath(root, id);
    writeTextAtomic(joinPath(dir, "picker.open"), "starting");
    // The picker window runs in the engine's Python (PySide6); the helper it may restart
    // runs in roto-env for the Roto node.
    const bool matte = isMatteRoot(root);
    std::vector<std::string> argv = {cfg.python, cfg.pickerScript, dir, std::to_string(idx), cfg.rotoScript, model,
                                     matte ? "Roto" : "Hint", matte ? rotoEnvPython(cfg) : cfg.python};
    // Resolve's own library/Qt settings must not leak into the picker's Qt.
    std::map<std::string, std::string> env = {
        {"PATH", enginePath(cfg)},       {"LD_LIBRARY_PATH", kEnvUnset},   {"QT_PLUGIN_PATH", kEnvUnset},
        {"QML2_IMPORT_PATH", kEnvUnset}, {"QT_QPA_PLATFORM_PLUGIN_PATH", kEnvUnset},
        {"PYTHONPATH", kEnvUnset},       {"PYTHONHOME", kEnvUnset},        {"DYLD_LIBRARY_PATH", kEnvUnset},
        {"DYLD_FRAMEWORK_PATH", kEnvUnset}};
    return spawnDetached(argv, env, dir, err);
}

Prompts readPrompts(const std::string& root, const std::string& id) {
    Prompts p;
    std::string s;
    if (!readText(joinPath(joinPath(root, id), "prompts.json"), s)) return p;
    static const std::regex fr("\"frame\"\\s*:\\s*(-?\\d+)");
    std::smatch m;
    if (!std::regex_search(s, m, fr)) return p;
    p.frame = std::stoi(m[1]);
    size_t pos = 0;  // one "points" key per object
    while ((pos = s.find("\"points\"", pos)) != std::string::npos) {
        ++p.objects;
        ++pos;
    }
    p.valid = p.objects > 0;
    return p;
}

static long long jsonSeq(const std::string& s) {
    static const std::regex re("\"seq\"\\s*:\\s*(\\d+)");
    std::smatch m;
    return std::regex_search(s, m, re) ? std::stoll(m[1]) : 0;
}

PreviewState previewState(const std::string& root, const std::string& id) {
    PreviewState p;
    std::string pv = previewDir(root, id), req, done;
    if (!readText(joinPath(pv, "request.json"), req)) return p;
    readText(joinPath(pv, "done.json"), done);
    p.pending = jsonSeq(req) > jsonSeq(done);
    static const std::regex re("\"error\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch m;
    if (!p.pending && std::regex_search(done, m, re)) p.error = m[1];
    return p;
}

bool trackWanted(const std::string& root, const std::string& id) {
    return fileExists(joinPath(joinPath(root, id), "want_track"));
}

// Called with the job's lock held, frames complete (or kept from an earlier track).
bool startRotoTrackLocked(const std::string& root, const std::string& id, const std::string& dir, int first,
                          int count, std::string* err) {
    std::string prompt;
    if (!readText(joinPath(dir, "prompts.json"), prompt)) {
        if (err) *err = tr("Press 'Pick…' first.");
        return false;
    }
    std::error_code ec;
    fs::remove(fsPath(joinPath(dir, "exitcode")), ec);
    fs::remove(fsPath(joinPath(dir, "cancel")), ec);
    fs::remove_all(fsPath(joinPath(dir, "masks")), ec);
    // prompts.json is {"frame": f, "objects": [...], "model": "..."}; add seq + count.
    std::string body = prompt.substr(prompt.find('{') + 1);
    std::ostringstream o;
    o << "{\"seq\": " << nowMs() << ", \"kind\": \"track\", \"first\": " << first << ", \"count\": " << count
      << ", ";
    if (isMatteRoot(root)) {  // Roto node: soft matte (MatAnyone 2 or SAM edges) + shapes keyed from the clip's start
        std::string matte = "matanyone";
        if (readText(joinPath(dir, "matte.txt"), matte)) matte.erase(matte.find_last_not_of(" \r\n") + 1);
        int start = 0;
        auto m = jobMem(root, id);
        start = m->spec.start;
        o << "\"matte\": \"" << (matte == "sam" ? "sam" : "matanyone") << "\", \"t0\": " << start
          << ", \"max_side\": 0, ";  // 0: full resolution (SAM still gets its own 1024 copy)
    }
    o << body;
    writeTextAtomic(joinPath(dir, "launched"), std::to_string(first) + " " + std::to_string(count) + "\n");
    std::ofstream(fsPath(joinPath(dir, "engine.log")), std::ios::app)
        << "[plugin] tracking requested for frames " << first << "-" << (first + count - 1) << "\n";
    if (!writeTextAtomic(joinPath(dir, "request.json"), o.str())) {
        if (err) *err = trf("Couldn't write to {path}", {{"path", dir}});
        return false;
    }
    fs::remove(fsPath(joinPath(dir, "want_track")), ec);
    return ensureRotoDaemon(root, err);
}

bool rotoDaemonAlive(const std::string& root) {
    return fileAgeSeconds(joinPath(root, "daemon.alive")) < 10 || fileAgeSeconds(joinPath(root, "daemon.starting")) < 60;
}

TrackStart requestTrack(const std::string& root, const std::string& id, std::string* err) {
    std::string dir = joinPath(root, id);
    auto m = jobMem(root, id);
    std::lock_guard<std::mutex> lock(m->mu);
    loadLocked(*m, dir);
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return TrackStart::Failed;
    };
    if (!m->loaded) return fail(tr("The tracking data was deleted. Press 'Pick…' again."));
    std::string prompt;
    if (!readText(joinPath(dir, "prompts.json"), prompt)) return fail(tr("Press 'Pick…' first."));
    std::error_code ec;
    if (fileExists(joinPath(dir, "launched")) && !fileExists(joinPath(dir, "exitcode"))) {
        if (rotoDaemonAlive(root)) return fail(tr("Tracking is already running. Press Stop first."));
        fs::remove(fsPath(joinPath(dir, "launched")), ec);  // the helper died: start over
    }
    m->haveStatus = false;
    // Frames already prepared by an earlier track: go straight away with the same range.
    std::string info;
    if (readText(joinPath(joinPath(dir, "sam"), "info.json"), info)) {
        static const std::regex fr("\"first\"\\s*:\\s*(\\d+)"), nr("\"n\"\\s*:\\s*(\\d+)");
        std::smatch a, b;
        int first = std::regex_search(info, a, fr) ? std::stoi(a[1]) : 0;
        int n = std::regex_search(info, b, nr) ? std::stoi(b[1]) : m->spec.count;
        return startRotoTrackLocked(root, id, dir, first, n, err) ? TrackStart::Started : TrackStart::Failed;
    }
    if ((int)m->done.size() >= m->spec.count)
        return startRotoTrackLocked(root, id, dir, 0, m->spec.count, err) ? TrackStart::Started : TrackStart::Failed;

    // Pressed again while capturing: track the captured part around the picked frame now.
    if (fileExists(joinPath(dir, "want_track")) && !m->done.empty()) {
        static const std::regex fr("\"frame\"\\s*:\\s*(-?\\d+)");
        std::smatch mm;
        int pf = std::regex_search(prompt, mm, fr) ? std::stoi(mm[1]) : 0;
        if (!m->done.count(pf))
            return fail(trf("Frame {n}, where you picked, isn't captured yet: play over it.", {{"n", std::to_string(pf)}}));
        int a = pf, b = pf;
        while (m->done.count(a - 1)) --a;
        while (m->done.count(b + 1)) ++b;
        if (b - a + 1 < 2) return fail(trf("Only one frame around frame {n} was captured: play more.", {{"n", std::to_string(pf)}}));
        return startRotoTrackLocked(root, id, dir, a, b - a + 1, err) ? TrackStart::Started : TrackStart::Failed;
    }
    fs::remove(fsPath(joinPath(dir, "exitcode")), ec);
    fs::remove(fsPath(joinPath(dir, "launched")), ec);
    writeTextAtomic(joinPath(dir, "want_track"), "1");
    return TrackStart::WaitingForFrames;
}

// ------------------------------------------------------------------ key names

std::string safeKeyName(const std::string& name) {
    std::string out;
    for (unsigned char c : name) {
        if (std::isalnum(c)) out += (char)std::tolower(c);
        else if (c == '-' || c == '_') out += (char)c;
        else if (c == ' ' || c == '.') out += '_';
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.substr(0, 64);
}

bool registerKeyName(const std::string& c, const std::string& name, const std::string& id, int start, int count,
                     bool linear) {
    std::string n = safeKeyName(name);
    if (n.empty() || id.empty()) return false;
    makeDirs(joinPath(c, "names"));
    std::ostringstream o;
    o << id << " " << start << " " << count << " " << (linear ? 1 : 0) << "\n";
    return writeTextAtomic(joinPath(joinPath(c, "names"), n + ".key"), o.str());
}

KeyRef lookupKeyName(const std::string& c, const std::string& name) {
    struct Entry {
        KeyRef ref;
        std::chrono::steady_clock::time_point at;
    };
    static std::mutex* mu = new std::mutex;
    static auto* cache = new std::map<std::string, Entry>;
    std::string n = safeKeyName(name);
    if (n.empty()) return {};
    auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(*mu);
    auto it = cache->find(c + "|" + n);
    if (it != cache->end() && now - it->second.at < std::chrono::milliseconds(500)) return it->second.ref;
    KeyRef r;
    std::string s;
    if (readText(joinPath(joinPath(c, "names"), n + ".key"), s)) {
        std::istringstream in(s);
        int lin = 0;
        if (in >> r.id >> r.start >> r.count >> lin) r.linear = lin == 1;
        else r = KeyRef{};
    }
    (*cache)[c + "|" + n] = {r, now};
    return r;
}

}  // namespace ck
