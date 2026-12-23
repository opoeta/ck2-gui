"""CorridorKey for Autodesk Flame: Media Panel > right-click a clip > CorridorKey > Key.
Exports the clip as EXR, opens it in the CorridorKey app and imports the foreground and matte that are
sent back next to the clip. Flame 2023.1 or newer (Linux, macOS)."""
import os
import shutil
import sys
import threading

sys.path.insert(0, os.path.join(os.path.expanduser("~"), ".ck2-gui", "flame"))
import ck2_client as ck2  # noqa: E402  (kept out of the hook folder: Flame loads every .py there as a hook)

_running = []  # Flame would delete a dialog and timer nobody refers to


def _qt():
    try:
        from PySide6 import QtCore, QtWidgets  # Flame 2025 and newer
    except ImportError:
        from PySide2 import QtCore, QtWidgets
    return QtCore, QtWidgets


def _message(text):
    _, QtWidgets = _qt()
    QtWidgets.QMessageBox.warning(None, "CorridorKey", text)


def _preset():
    """Flame's own 16-bit OpenEXR sequence preset; its folders differ between versions."""
    import flame
    e = flame.PyExporter
    root = e.get_presets_dir(e.PresetVisibility.Autodesk, e.PresetType.Image_Sequence)
    found = sorted(os.path.join(d, f) for d, _, files in os.walk(root) for f in files
                   if f.lower().endswith(".xml") and "openexr" in f.lower() and "16" in f)
    if not found:
        raise ck2.Failed(ck2.t("No 16-bit OpenEXR export preset in {folder}", folder=root))
    return min(found, key=lambda f: any(w in f.lower() for w in ("dwa", "b44")))  # those two lose detail


def _frames_folder(root):
    """The exporter may add folders of its own: the one that holds the frames."""
    found = [d for d, _, files in os.walk(root) if any(f.lower().endswith(".exr") for f in files)]
    if len(found) != 1:
        raise ck2.Failed(ck2.t("Flame's export of the clip isn't one sequence (does it have several tracks or channels?)"))
    return found[0]


def _is_linear(clip):
    """True: scene-linear, False: video. The app reads nothing else: log would come back with wrong colours."""
    name = str(clip.get_colour_space())
    space = name.lower()
    if any(w in space for w in ("linear", "acescg", "aces2065")):
        return True
    video = any(w in space for w in ("709", "srgb", "601", "video"))
    if space not in ("", "none", "unknown") and ("log" in space or not video):
        raise ck2.Failed(ck2.t("This clip's colour space is {space}. Convert it to scene-linear first, then key the "
                               "converted clip.", space=name))
    return False


def _key(selection):
    import flame
    QtCore, QtWidgets = _qt()
    clip = selection[0]
    name = str(clip.name).strip("'\"")
    reel = clip.parent  # now: the clip may be moved or deleted while the app works
    try:
        ck2.command()  # say so before a long export
        linear = _is_linear(clip)
    except Exception as e:
        return _message(str(e))
    parent = QtWidgets.QFileDialog.getExistingDirectory(None, ck2.t("Output folder"), os.path.expanduser("~"))
    if not parent:
        return
    out = ck2.new_folder(parent, name)
    source = os.path.join(out, "source")
    os.makedirs(source)
    try:
        exporter = flame.PyExporter()
        exporter.foreground = True  # the frames must be there when it returns
        exporter.export(clip, _preset(), source)
        args = ["ui", "--host", "Flame", "--input", _frames_folder(source), "--output_dir", out,
                "--outputs", "alpha", "fg", "--format", "exr"] + (["--linear"] if linear else [])
    except Exception as e:
        shutil.rmtree(out, ignore_errors=True)
        return _message(str(e))

    state = {"done": 0, "total": 0, "text": ck2.t("Starting CorridorKey"), "cancel": False}

    def tick(done, total, text):
        state.update(done=done, total=total, text=text)
        return state["cancel"]

    def work():
        try:
            state["outputs"] = ck2.run(args, tick)
        except ck2.Cancelled:
            state["error"] = ""
        except Exception as e:
            state["error"] = str(e)
    thread = threading.Thread(target=work)
    thread.start()

    box = QtWidgets.QProgressDialog(ck2.t("Starting CorridorKey"), ck2.t("Cancel"), 0, 0)
    box.setWindowTitle("CorridorKey: " + name)
    box.setAutoClose(False)
    box.setAutoReset(False)
    box.canceled.connect(lambda: state.update(cancel=True))
    box.show()
    timer = QtCore.QTimer()

    def poll():  # in the main thread: Flame's API may only be used there
        if thread.is_alive():
            box.setMaximum(state["total"])
            box.setValue(state["done"])
            box.setLabelText(state["text"][-90:])
            return
        timer.stop()
        box.deleteLater()
        _running.remove((box, timer))
        shutil.rmtree(source, ignore_errors=True)
        if "outputs" not in state:
            shutil.rmtree(out, ignore_errors=True)
            return state["error"] and _message(state["error"])
        try:
            for which in ("fg", "alpha"):
                pattern, first, last = ck2.sequence(state["outputs"][which])
                frames = "%06d" % first if first == last else "[%06d-%06d]" % (first, last)
                if not flame.import_clips(pattern.replace("%06d", frames), reel):
                    raise ck2.Failed(pattern)
        except Exception as e:
            _message(ck2.t("The key is in {folder}, but Flame couldn't import it: {error}", folder=out, error=e))
    timer.timeout.connect(poll)
    timer.start(300)
    _running.append((box, timer))


def _one_clip(selection):
    import flame
    return len(selection) == 1 and isinstance(selection[0], flame.PyClip)


def get_media_panel_custom_ui_actions():
    return [{"name": "CorridorKey", "actions": [
        {"name": ck2.t("Key"), "isVisible": _one_clip, "execute": _key, "minimumVersion": "2023.1"}]}]
