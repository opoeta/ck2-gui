"""CorridorKey for DaVinci Resolve: Workspace > Scripts > CorridorKey on the Edit page.
Keys the selected clip (or the one under the playhead) and puts the cutout on the track above.
Resolve runs menu scripts in their own process, so waiting here doesn't freeze it."""
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.expanduser("~"), ".ck2-gui", "resolve"))
import ck2_client as ck2  # noqa: E402

MOVIES = (".mp4", ".mov", ".mkv", ".avi", ".mxf", ".m4v", ".webm")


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


def key(project, progress):
    timeline = project.GetCurrentTimeline()
    if timeline is None:
        raise ck2.Failed("Open a timeline first.")
    item = selected(timeline)
    media = item.GetMediaPoolItem()
    path = media.GetClipProperty("File Path") if media else ""
    if not path.lower().endswith(MOVIES):
        raise ck2.Failed("This clip isn't a video file (%s)." % (path or item.GetName()))
    first, last = item.GetSourceStartFrame(), item.GetSourceEndFrame()
    if abs((last - first) - (item.GetEnd() - item.GetStart())) > 1:
        raise ck2.Failed("Clips with a changed speed, or another frame rate than the timeline, aren't supported.")

    out = ck2.new_folder(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0])
    try:  # nothing after the clip's last frame is needed
        made = ck2.run(["key", "--input", path, "--output_dir", out, "--outputs", "cutout",
                        "--frames", int(last) + 1], progress.tick)["cutout"]
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    pool = project.GetMediaPool()
    new = pool.ImportMedia([made])
    if not new:
        raise ck2.Failed("Resolve couldn't import " + made)
    new[0].SetClipProperty("Alpha mode", "Straight")
    placed = pool.AppendToTimeline([{"mediaPoolItem": new[0], "startFrame": first, "endFrame": last, "mediaType": 1,
                                     "trackIndex": free_track(timeline, item), "recordFrame": item.GetStart()}])
    if not placed or not placed[0]:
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
