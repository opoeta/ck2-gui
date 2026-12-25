

# ---------------------------------------------------------------- CorridorKey: an empty matte is no hint
# Joined to the engine's start-up hook by jobs.engine_hook; the engine's files aren't changed.
# The engine gives each window the last one's matte as its hint, and is told to trust it. When nobody is in the
# picture yet that matte is black, and stays black for the rest of the clip after the subject walks in. The model has
# values for this: 0, this frame has no hint, and -1, decide what the subject is.
import os
import sys


def drop_empty(hint, quality):
    """The trust of each frame (batch, frame), with the empty hints taken out."""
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


class PatchFinder:
    """Patches one of the engine's modules when the engine imports it."""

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


def patch_hints(module):
    try:
        patch_stage1(module)
    except AttributeError as e:  # another version of the engine
        print("[ck2] empty hints stay as they are: %s" % e, flush=True)


if os.environ.get("CK2_EMPTY_HINTS") == "1":
    sys.meta_path.insert(0, PatchFinder("corridorkey.stage1", patch_hints))


# ---------------------------------------------------------------- CorridorKey: say how many frames are written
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


sys.meta_path.insert(0, PatchFinder("corridorkey.video_io", patch_writers))


# ---------------------------------------------------------------- CorridorKey: from any frame of the clip
# The engine takes a number of frames, but only from the clip's start or middle. A hint video is as long as the clip.

def patch_video_io(module, at):
    """at: [the first frame], read again for each run."""
    video, folder, hints = module.probe_video_meta, module.probe_frame_dir_meta, module.SequentialHintFrameDirWindowReader

    def none_left():
        raise RuntimeError("the clip has no frame %d" % (at[0] + 1))

    def probe_video_meta(path, *, num_frames, **kw):
        first = at[0]
        meta = video(path, num_frames=first + num_frames if num_frames > 0 else -1, **kw)
        meta.update(start_frame=first, num_frames=meta["num_frames"] - first)
        return meta if meta["num_frames"] > 0 else none_left()

    def probe_frame_dir_meta(path, *, num_frames, **kw):
        first = at[0]
        meta = folder(path, num_frames=first + num_frames if num_frames > 0 else -1, **kw)
        meta["frame_paths"] = meta["frame_paths"][first:]
        meta.update(start_frame=first, num_frames=len(meta["frame_paths"]))  # start_frame: for a hint that is a video
        return meta if meta["num_frames"] > 0 else none_left()

    class HintFrames(hints):
        def __init__(self, path, meta):
            first = at[0]
            super().__init__(path, dict(meta, num_frames=first + meta["num_frames"]))  # it checks that there are enough
            self.meta, self.paths = meta, self.paths[first:]

    module.probe_video_meta, module.probe_frame_dir_meta = probe_video_meta, probe_frame_dir_meta
    module.SequentialHintFrameDirWindowReader = HintFrames


# ---------------------------------------------------------------- CorridorKey: some parts of the clip only
# Each range is keyed by itself, and all go into the same files with black between them, so that the files go on
# running along with the clip.

class OneFile:
    """A writer of the engine's that stays open from one range to the next."""

    def __init__(self, writer):
        self.writer, self.gap = writer, 0

    def write_many(self, frames):
        if self.gap:
            black = frames[:1] * 0
            for _ in range(self.gap):
                self.writer.write_many(black)
            self.gap = self.writer.ck2_count = 0
        self.writer.write_many(frames)

    def release(self):
        pass  # patch_ranges does it after the last range


def patch_ranges(module, at, ranges):
    run, files = module.run_inference, {}

    def kept(make):
        def writer(path, *a, **kw):
            if path not in files:
                files[path] = OneFile(make(path, *a, **kw))
            return files[path]
        return writer

    def run_ranges(model, source, out, cfg, *a, **kw):
        done, total = 0, sum(z - y + 1 for y, z in ranges)
        try:
            for k, (first, last) in enumerate(ranges):
                at[0], cfg.num_frames = first, last - first + 1
                print("[ck2] range %d/%d: %d+%d of %d" % (k + 1, len(ranges), done, cfg.num_frames, total), flush=True)
                if k:
                    kw["initial_hint_path"] = None  # it is of the first frame
                    for f in files.values():
                        f.gap = first - ranges[k - 1][1] - 1
                        f.writer.ck2_count = 0
                run(model, source, out, cfg, *a, **kw)
                done += cfg.num_frames
        finally:
            opened = [f.writer for f in files.values()]
            files.clear()
            for w in opened:
                w.release()
    module.run_inference = run_ranges
    for name in ("ThreadedVideoWriter", "ExrSequenceWriter"):
        setattr(module, name, kept(getattr(module, name)))


FIRST = [int(os.environ.get("CK2_FIRST_FRAME") or 0)]
RANGES = [tuple(map(int, x.split("-"))) for x in os.environ.get("CK2_RANGES", "").split(",") if x]
if FIRST[0] > 0 or RANGES:
    sys.meta_path.insert(0, PatchFinder("corridorkey.video_io", lambda module: patch_video_io(module, FIRST)))
if RANGES:
    sys.meta_path.insert(0, PatchFinder("corridorkey.runtime", lambda module: patch_ranges(module, FIRST, RANGES)))
