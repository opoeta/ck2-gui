"""Lets DaVinci Resolve read what the app can't: camera RAW and other formats become a movie.
Used by the Resolve plugin, and run by the app itself (needs Resolve Studio, open):
    python ck2_resolve.py <clip or folder of frames> <movie.mov> <file that cancels when it appears>
Python 3.7+, standard library only."""
import os
import shutil
import sys
import time

from ck2_client import Cancelled, Failed

CODECS = ("ProRes4444", "DNxHR444_12", "DNxHR444_10", "DNxHR444", "DNxHRHQX_12", "DNxHRHQX", "ProRes422HQ")
TEMP = "CorridorKey temporary"


def append(pool, timeline, media, first, length, **where):
    """Puts length frames of media on the timeline (the current one). Whether endFrame itself is included
    isn't documented, and one past the end of the file may be refused: try both. length None: the whole clip."""
    for end in (first + length, first + length - 1) if length else (None,):
        part = {"startFrame": first, "endFrame": end} if length else {}
        placed = [i for i in pool.AppendToTimeline([dict(where, mediaPoolItem=media, mediaType=1, **part)]) or [] if i]
        if placed and (not length or placed[0].GetEnd() - placed[0].GetStart() <= length):
            return placed[0]
        if placed:
            timeline.DeleteClips(placed)
    return None


def render(project, media, first, length, fps, folder, name, tick):
    """length frames of the clip as a movie, made by Resolve in a temporary timeline: no grade or sizing,
    the clip's own shape, at most 4096 wide."""
    if project.IsRenderingInProgress():
        raise Failed("Resolve is rendering. Try again when it's done.")
    codec = next((c for c in CODECS if c in (project.GetRenderCodecs("mov") or {}).values()), None)
    if codec is None:
        raise Failed("Resolve offers no suitable codec to read this clip with.")
    try:
        width, height = (int(n) for n in media.GetClipProperty("Resolution").split("x"))
    except (AttributeError, ValueError):
        raise Failed("Resolve doesn't tell this clip's resolution.")
    scale = min(1, 4096.0 / width)
    width, height = (int(n * scale) // 2 * 2 for n in (width, height))

    pool, job, before = project.GetMediaPool(), None, project.GetCurrentTimeline()
    kept = project.SaveAsNewRenderPreset(TEMP)  # your settings on the Deliver page come back afterwards
    temp = pool.CreateEmptyTimeline("%s %s %d" % (TEMP, name, time.time()))
    try:
        if not temp or not project.SetCurrentTimeline(temp):
            raise Failed("Resolve couldn't make a temporary timeline.")
        temp.SetSetting("useCustomSettings", "1")
        for k, v in (("timelineFrameRate", str(fps)), ("timelineResolutionWidth", str(width)),
                     ("timelineResolutionHeight", str(height))):
            temp.SetSetting(k, v)
        if append(pool, temp, media, first, length) is None:
            raise Failed("Resolve couldn't put the clip in a temporary timeline.")
        project.SetCurrentRenderMode(1)
        if not (project.SetCurrentRenderFormatAndCodec("mov", codec) and project.SetRenderSettings({
                "SelectAllFrames": True, "TargetDir": folder, "CustomName": name, "ExportVideo": True,
                "ExportAudio": False, "FormatWidth": width, "FormatHeight": height})):
            raise Failed("Resolve refused the render settings.")
        job = project.AddRenderJob()
        if not job or not project.StartRendering([job]):
            raise Failed("Resolve couldn't start rendering the clip.")
        while True:
            busy = project.IsRenderingInProgress()  # asked first, so that the status below is the final one
            status = project.GetRenderJobStatus(job) or {}
            if tick(status.get("CompletionPercentage", 0), 100, "Resolve is reading the clip"):
                project.StopRendering()
                raise Cancelled()
            if not busy:
                break
            time.sleep(0.3)
        files = [f for f in os.listdir(folder) if f.lower().endswith(".mov")]
        if status.get("CompletionPercentage") != 100 or not files:
            raise Failed("Resolve couldn't render the clip. " + str(status.get("Error", "")))
        return os.path.join(folder, files[0])
    finally:
        if job:
            project.DeleteRenderJob(job)
        if before:
            project.SetCurrentTimeline(before)
        if temp:
            pool.DeleteTimelines([temp])
        if kept:
            project.LoadRenderPreset(TEMP)
            project.DeleteRenderPreset(TEMP)


# ---------------------------------------------------------------- from outside Resolve

def connect():
    if sys.platform == "win32":
        api = os.path.join(os.environ.get("PROGRAMDATA", r"C:\ProgramData"),
                           r"Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting")
        lib = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll"
    elif sys.platform == "darwin":
        api = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
        lib = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
    else:
        api, lib = "/opt/resolve/Developer/Scripting", "/opt/resolve/libs/Fusion/fusionscript.so"
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", lib)
    sys.path.append(os.path.join(os.environ.get("RESOLVE_SCRIPT_API", api), "Modules"))
    try:
        import DaVinciResolveScript
        resolve = DaVinciResolveScript.scriptapp("Resolve")
    except (Exception, SystemExit):  # Blackmagic's module exits when it finds no Resolve
        resolve = None
    project = resolve and resolve.GetProjectManager().GetCurrentProject()
    if not project:
        raise Failed("Camera RAW is read through DaVinci Resolve Studio. Open it with a project, check that "
                     "Preferences > System > General > External scripting using is Local, and try again.")
    return resolve, project


def convert(resolve, project, source, movie, tick):
    """Everything goes into a temporary bin, so that nothing of the user's is touched."""
    pool = project.GetMediaPool()
    before = pool.GetCurrentFolder()
    part = movie + ".part"
    os.makedirs(part)
    temp = None
    try:
        temp = pool.AddSubFolder(pool.GetRootFolder(), "%s %d" % (TEMP, time.time()))
        if not temp or not pool.SetCurrentFolder(temp):
            raise Failed("Resolve couldn't make a temporary bin.")
        media = [m for m in resolve.GetMediaStorage().AddItemListToMediaPool([{"media": source}]) or []
                 if "x" in (m.GetClipProperty("Resolution") or "")]
        if not media:
            raise Failed("Resolve can't read " + source)
        made = render(project, media[0], 0, None, media[0].GetClipProperty("FPS"), part,
                      os.path.splitext(os.path.basename(movie))[0], tick)
        os.replace(made, movie)
    finally:
        if before:
            pool.SetCurrentFolder(before)
        if temp:
            pool.DeleteFolders([temp])
        shutil.rmtree(part, ignore_errors=True)


def main(source, movie, cancel):
    def tick(done, total, text):
        print("raw %d/%d" % (done, total), flush=True)
        return os.path.exists(cancel)
    try:
        convert(*connect(), source=source, movie=movie, tick=tick)
    except Cancelled:
        return 3
    except Exception as e:
        print("[error] %s" % e, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
