"""CorridorKey for DaVinci Resolve: Workspace > Scripts > CorridorKey on the Edit page.
Opens the selected clip (or the one under the playhead) in the CorridorKey app, and puts the cutout that
you send back on the track above.
Camera RAW and frame sequences, which the app can't read, are first rendered by Resolve itself.
Resolve runs menu scripts in their own process, so waiting here doesn't freeze it."""
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.expanduser("~"), ".ck2-gui", "resolve"))
import ck2_client as ck2  # noqa: E402
import ck2_resolve  # noqa: E402

MOVIES = (".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm")  # what the app reads by itself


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
        ttk.Button(self.root, text=ck2.t("Cancel"), command=self.stop).pack(pady=10)

    def stop(self):
        self.cancel = True

    def tick(self, done, total, text):
        text = ck2.t(text)
        if self.root is None:
            if text != self.last:
                print(text)
            self.last = text
        else:
            self.label["text"] = text[-90:]
            self.bar["value"] = ck2.percent(done, total)
            self.root.update()
        return self.cancel

    def step_back(self):
        if self.root is not None:
            self.root.attributes("-topmost", False)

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
        raise ck2.Failed(ck2.t("Select one clip."))
    item = items[0] if items else timeline.GetCurrentVideoItem()
    if item is None:
        raise ck2.Failed(ck2.t("Select a clip, or put the playhead on one."))
    return item


def track_of(timeline, item):
    for t in range(1, timeline.GetTrackCount("video") + 1):
        if any(i.GetUniqueId() == item.GetUniqueId() for i in timeline.GetItemListInTrack("video", t) or []):
            return t
    raise ck2.Failed(ck2.t("Can't find the clip's track."))


def free_track(timeline, item):
    """The first track above the clip with nothing at the clip's place; a new one if there is none."""
    count = timeline.GetTrackCount("video")
    for t in range(track_of(timeline, item) + 1, count + 1):
        if all(i.GetEnd() <= item.GetStart() or i.GetStart() >= item.GetEnd()
               for i in timeline.GetItemListInTrack("video", t) or []):
            return t
    if not timeline.AddTrack("video"):
        raise ck2.Failed(ck2.t("Resolve couldn't add a video track."))
    return count + 1


def key(project, progress):
    timeline = project.GetCurrentTimeline()
    if timeline is None:
        raise ck2.Failed(ck2.t("Open a timeline first."))
    item = selected(timeline)
    media = item.GetMediaPoolItem()
    path = media.GetClipProperty("File Path") if media else ""
    if not path:
        raise ck2.Failed(ck2.t("This clip has no file of its own ({name}).", name=item.GetName()))
    first, last = item.GetSourceStartFrame(), item.GetSourceEndFrame()
    if abs((last - first) - (item.GetEnd() - item.GetStart())) > 1:
        raise ck2.Failed(ck2.t("Clips with a changed speed, or another frame rate than the timeline, aren't supported."))

    name = os.path.splitext(os.path.basename(path))[0].split("[")[0].strip("._ ") or "clip"  # shot.[0001-0100].dng
    out = ck2.new_folder(os.path.dirname(path), name)
    rendered = None
    try:
        if not path.lower().endswith(MOVIES):
            length = item.GetEnd() - item.GetStart()
            path = rendered = ck2_resolve.render(project, media, first, length, timeline.GetSetting("timelineFrameRate"),
                                                 out, name + "_source", progress.tick)
            first, last = 0, length
        # nothing after the clip's last frame is needed
        progress.step_back()  # stays open, but not in front of the app's window
        made = ck2.run(["ui", "--input", path, "--output_dir", out, "--host", "DaVinci Resolve",
                        "--frames", int(last) + 1], progress.tick)["cutout"]
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    if rendered:
        os.remove(rendered)
    project.SetCurrentTimeline(timeline)  # another one may have been opened in the meantime
    pool = project.GetMediaPool()
    new = pool.ImportMedia([made])
    if not new:
        raise ck2.Failed(ck2.t("Resolve couldn't import {file}", file=made))
    new[0].SetClipProperty("Alpha mode", "Straight")
    if not ck2_resolve.append(pool, timeline, new[0], first, item.GetEnd() - item.GetStart(),
                              trackIndex=free_track(timeline, item), recordFrame=item.GetStart()):
        raise ck2.Failed(ck2.t("The cutout is in the Media Pool, but Resolve didn't put it in the timeline."))
    item.SetClipEnabled(False)  # or the green screen shows through the cutout


def main(resolve):
    progress = Progress()
    try:
        key(resolve.GetProjectManager().GetCurrentProject(), progress)
    except ck2.Cancelled:
        print("CorridorKey: cancelled")
    except Exception as e:
        progress.message(ck2.t(str(e)))  # ck2_resolve.py speaks English: the app reads its lines too
    finally:
        progress.close()


if "resolve" in globals():  # Resolve gives its scripts this name
    main(resolve)  # noqa: F821
