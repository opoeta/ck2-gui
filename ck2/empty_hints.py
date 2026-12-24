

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


class Stage1Finder:
    """Patches corridorkey.stage1 when the engine imports it."""

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if name != "corridorkey.stage1":
            return None
        import importlib.util
        sys.meta_path.remove(cls)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            try:
                patch_stage1(module)
            except AttributeError as e:  # another version of the engine
                print("[ck2] empty hints stay as they are: %s" % e, flush=True)
        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("CK2_EMPTY_HINTS") == "1":
    sys.meta_path.insert(0, Stage1Finder)
