"""CorridorKey for DaVinci Resolve: Workspace > Scripts > CorridorKey on the Edit page.
Keys the selected clip (or the one under the playhead) and puts the cutout on the track above.
Camera RAW and frame sequences, which the app can't read, are first rendered by Resolve itself.
Resolve runs menu scripts in their own process, so waiting here doesn't freeze it."""
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.expanduser("~"), ".ck2-gui", "resolve"))
import ck2_client as ck2  # noqa: E402

MOVIES = (".mp4", ".mov", ".mkv", ".avi", ".mxf", ".m4v", ".webm")
CODECS = ("ProRes4444", "DNxHR444_12", "DNxHR444_10", "DNxHR444", "DNxHRHQX_12", "DNxHRHQX", "ProRes422HQ")


class Progress:
    """A small window; without tkinter (some Linux Pythons) the lines go to Workspace > Console."""

    def __init__(self):
        self.cancel, self.last = False, ""
        try:
            import tkinter
            from tkinter import ttk
            self.root = tkinter.Tk()
        except Exception:
            self.root = None
            return
        self.root.title("CorridorKey")
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self.stop)
        self.label = ttk.Label(self.root, width=70)
        self.label.pack(padx=12, pady=8)
        self.bar = ttk.Progressbar(self.root, length=420)
        self.bar.pack(padx=12)
        ttk.Button(self.root, text="Cancel", command=self.stop).pack(pady=10)

    def stop(self):
        self.cancel = True

    def tick(self, done, total, text):
        if self.root is None:
            if text != self.last:
                print(text)
            self.last = text
        else:
            self.label["text"] = text[-90:]
            self.bar["value"] = 100 * done / total if total else 0
            self.root.update()
        return self.cancel

    def message(self, text):
        print("CorridorKey: " + text)
        if self.root is not None:
            from tkinter import messagebox
            messagebox.showwarning("CorridorKey", text, parent=self.root)

    def close(self):
        if self.root is not None:
            self.root.destroy()


def selected(timeline):
    items = []
    if callable(getattr(timeline, "GetSelectedClips", None)):  # newer versions
        items = [i for i in timeline.GetSelectedClips() or [] if i.GetTrackTypeAndIndex()[0] == "video"]
    if len(items) > 1:
        raise ck2.Failed("Select one clip.")
    item = items[0] if items else timeline.GetCurrentVideoItem()
    if item is None:
        raise ck2.Failed("Select a clip, or put the playhead on one.")
    return item


def track_of(timeline, item):
    for t in range(1, timeline.GetTrackCount("video") + 1):
        if any(i.GetUniqueId() == item.GetUniqueId() for i in timeline.GetItemListInTrack("video", t) or []):
            return t
    raise ck2.Failed("Can't find the clip's track.")


def free_track(timeline, item):
    """The first track above the clip with nothing at the clip's place; a new one if there is none."""
    count = timeline.GetTrackCount("video")
    for t in range(track_of(timeline, item) + 1, count + 1):
        if all(i.GetEnd() <= item.GetStart() or i.GetStart() >= item.GetEnd()
               for i in timeline.GetItemListInTrack("video", t) or []):
            return t
    if not timeline.AddTrack("video"):
        raise ck2.Failed("Resolve couldn't add a video track.")
    return count + 1


def append(pool, timeline, item, media, first, **where):
    """Puts media on the timeline (the current one), as long as item is. Whether endFrame itself is included
    isn't documented, and one past the end of the file may be refused: try both."""
    length = item.GetEnd() - item.GetStart()
    for end in (first + length, first + length - 1):
        placed = [i for i in pool.AppendToTimeline([dict(where, mediaPoolItem=media, startFrame=first, endFrame=end,
                                                         mediaType=1)]) or [] if i]
        if placed and placed[0].GetEnd() - placed[0].GetStart() <= length:
            return placed[0]
        if placed:
            timeline.DeleteClips(placed)
    return None


def render(project, timeline, item, media, folder, name, progress):
    """The used part of the clip as a movie, made by Resolve in a temporary timeline: no grade or sizing,
    the clip's own shape, at most 4096 wide."""
    if project.IsRenderingInProgress():
        raise ck2.Failed("Resolve is rendering. Try again when it's done.")
    codec = next((c for c in CODECS if c in (project.GetRenderCodecs("mov") or {}).values()), None)
    if codec is None:
        raise ck2.Failed("Resolve offers no suitable codec to read this clip with.")
    try:
        width, height = (int(n) for n in media.GetClipProperty("Resolution").split("x"))
    except (AttributeError, ValueError):
        raise ck2.Failed("Resolve doesn't tell this clip's resolution.")
    scale = min(1, 4096.0 / width)
    width, height = (int(n * scale) // 2 * 2 for n in (width, height))

    pool, preset, job = project.GetMediaPool(), "CorridorKey temporary", None
    kept = project.SaveAsNewRenderPreset(preset)  # your settings on the Deliver page come back afterwards
    temp = pool.CreateEmptyTimeline("CorridorKey temporary " + os.path.basename(folder))
    try:
        if not temp or not project.SetCurrentTimeline(temp):
            raise ck2.Failed("Resolve couldn't make a temporary timeline.")
        temp.SetSetting("useCustomSettings", "1")
        for k, v in (("timelineFrameRate", timeline.GetSetting("timelineFrameRate")),
                     ("timelineResolutionWidth", str(width)), ("timelineResolutionHeight", str(height))):
            temp.SetSetting(k, v)
        if append(pool, temp, item, media, item.GetSourceStartFrame()) is None:
            raise ck2.Failed("Resolve couldn't put the clip in a temporary timeline.")
        project.SetCurrentRenderMode(1)
        if not (project.SetCurrentRenderFormatAndCodec("mov", codec) and project.SetRenderSettings({
                "SelectAllFrames": True, "TargetDir": folder, "CustomName": name, "ExportVideo": True,
                "ExportAudio": False, "FormatWidth": width, "FormatHeight": height})):
            raise ck2.Failed("Resolve refused the render settings.")
        job = project.AddRenderJob()
        if not job or not project.StartRendering([job]):
            raise ck2.Failed("Resolve couldn't start rendering the clip.")
        while True:
            busy = project.IsRenderingInProgress()  # asked first, so that the status below is the final one
            status = project.GetRenderJobStatus(job) or {}
            if progress.tick(status.get("CompletionPercentage", 0), 100, "Resolve is reading the clip"):
                project.StopRendering()
                raise ck2.Cancelled()
            if not busy:
                break
            time.sleep(0.3)
        files = [f for f in os.listdir(folder) if f.lower().endswith(".mov")]
        if status.get("CompletionPercentage") != 100 or not files:
            raise ck2.Failed("Resolve couldn't render the clip. " + str(status.get("Error", "")))
        return os.path.join(folder, files[0])
    finally:
        if job:
            project.DeleteRenderJob(job)
        project.SetCurrentTimeline(timeline)
        if temp:
            pool.DeleteTimelines([temp])
        if kept:
            project.LoadRenderPreset(preset)
            project.DeleteRenderPreset(preset)


def key(project, progress):
    timeline = project.GetCurrentTimeline()
    if timeline is None:
        raise ck2.Failed("Open a timeline first.")
    item = selected(timeline)
    media = item.GetMediaPoolItem()
    path = media.GetClipProperty("File Path") if media else ""
    if not path:
        raise ck2.Failed("This clip has no file of its own (%s)." % item.GetName())
    first, last = item.GetSourceStartFrame(), item.GetSourceEndFrame()
    if abs((last - first) - (item.GetEnd() - item.GetStart())) > 1:
        raise ck2.Failed("Clips with a changed speed, or another frame rate than the timeline, aren't supported.")

    name = os.path.splitext(os.path.basename(path))[0].split("[")[0].strip("._ ") or "clip"  # shot.[0001-0100].dng
    out = ck2.new_folder(os.path.dirname(path), name)
    rendered = None
    try:
        if not path.lower().endswith(MOVIES):
            path = rendered = render(project, timeline, item, media, out, name + "_source", progress)
            first, last = 0, item.GetEnd() - item.GetStart()
        # nothing after the clip's last frame is needed
        made = ck2.run(["key", "--input", path, "--output_dir", out, "--outputs", "cutout",
                        "--frames", int(last) + 1], progress.tick)["cutout"]
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    if rendered:
        os.remove(rendered)
    pool = project.GetMediaPool()
    new = pool.ImportMedia([made])
    if not new:
        raise ck2.Failed("Resolve couldn't import " + made)
    new[0].SetClipProperty("Alpha mode", "Straight")
    if not append(pool, timeline, item, new[0], first, trackIndex=free_track(timeline, item),
                  recordFrame=item.GetStart()):
        raise ck2.Failed("The cutout is in the Media Pool, but Resolve didn't put it in the timeline.")
    item.SetClipEnabled(False)  # or the green screen shows through the cutout


def main(resolve):
    progress = Progress()
    try:
        key(resolve.GetProjectManager().GetCurrentProject(), progress)
    except ck2.Cancelled:
        print("CorridorKey: cancelled")
    except Exception as e:
        progress.message(str(e))
    finally:
        progress.close()


if "resolve" in globals():  # Resolve gives its scripts this name
    main(resolve)  # noqa: F821
