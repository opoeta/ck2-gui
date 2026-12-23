"""CorridorKey for Nuke: exports the selected node, opens it in the CorridorKey app and builds the keyed
branch from what is sent back; removal runs in the background. Nuke 13 or newer."""
import os
import re
import shutil
import threading

import ck2_client as ck2
import nuke

t = ck2.t


def _export(node, folder, first, last, ext, f):
    """Frames numbered from 0. Raw values in the working space (scene-linear) with every pixel of format `f`,
    so the result matches the plate whatever its file format, colourspace or bounding box is."""
    os.makedirs(folder)
    made = []

    def add(cls, **knobs):
        n = getattr(nuke.nodes, cls)(inputs=[made[-1] if made else node], **knobs)
        made.append(n)
        return n
    try:
        if ext == "png":  # a mask: the alpha, or the red channel of a node without one
            c = "a" if "rgba.alpha" in node.channels() else "r"
            add("Expression", expr0=c, expr1=c, expr2=c)
        add("Reformat", type="to box", box_fixed=True, box_width=f.width(), box_height=f.height(),
            resize="none", center=False, black_outside=True)
        add("Crop")["box"].setValue([0, 0, f.width(), f.height()])
        add("TimeOffset", time_offset=-first)
        w = add("Write", file=folder.replace("\\", "/") + "/frame_%06d." + ext, file_type=ext, channels="rgb")
        w["raw"].setValue(True)
        nuke.execute(w, 0, last - first)  # shows Nuke's own progress bar with Cancel
    finally:
        for n in reversed(made):
            nuke.delete(n)


def _name(base):
    n = 1
    while nuke.exists("%s%d" % (base, n)):
        n += 1
    return "%s%d" % (base, n)


def _place(n, node, dx, dy):
    n.setXYpos(node.xpos() + dx, node.ypos() + dy)
    return n


def _read(folder, first, node, name, dx):
    """Read of a result, dx beside `node`, starting at frame `first`."""
    pattern, a, b = ck2.sequence(folder)
    r = nuke.nodes.Read(file=pattern, first=a, last=b, origfirst=a, origlast=b, name=_name(name))
    r["raw"].setValue(True)  # written in the same space it was exported from
    r["frame_mode"].setValue("start at")
    r["frame"].setValue(str(first))
    _place(r, node, dx, 0)
    f = node.format()
    if f.pixelAspect() == 1:
        return r
    name = "ck2_%dx%d_%g" % (f.width(), f.height(), f.pixelAspect())
    nuke.addFormat("%d %d %g %s" % (f.width(), f.height(), f.pixelAspect(), name))
    squeezed = nuke.nodes.Reformat(inputs=[r], resize="none", center=False)  # the EXRs say square pixels
    squeezed["format"].setValue(name)
    return _place(squeezed, node, dx, 90)


def build_key(node, outputs, first):
    """fg + alpha -> Copy -> Premult, next to the plate."""
    with nuke.root():
        fg = _read(outputs["fg"], first, node, "CK_fg", 120)
        alpha = _read(outputs["alpha"], first, node, "CK_alpha", 240)
        copy = nuke.nodes.Copy(inputs=[fg, alpha], from0="rgba.red", to0="rgba.alpha")
        return _place(nuke.nodes.Premult(inputs=[_place(copy, node, 120, 130)]), node, 120, 180)


def build_remove(node, outputs, first):
    with nuke.root():
        return _read(outputs["clean"], first, node, "CK_clean", 120)


def start(title, args, out, temp, finish):
    """Runs the app in a thread. finish(outputs) is called in Nuke's main thread. Returns the thread."""
    def work():
        task = nuke.ProgressTask(title)
        problem = None

        def tick(done, total, text):
            task.setMessage(text[-100:])
            if total:
                task.setProgress(int(100 * done / total))
            return task.isCancelled()
        try:
            outputs = ck2.run(args, tick)
            nuke.executeInMainThread(finish, (outputs,))
        except Exception as e:
            if not isinstance(e, ck2.Cancelled):
                problem = str(e)
            shutil.rmtree(out, ignore_errors=True)  # our own new folder, half written
        finally:
            for d in temp:
                shutil.rmtree(d, ignore_errors=True)
            del task
        if problem:
            nuke.executeInMainThread(nuke.message, ("CorridorKey: " + problem,))
    t = threading.Thread(target=work)
    t.start()
    return t


def key(node, first, last, parent):
    out = ck2.new_folder(parent, node.name())
    src = os.path.join(out, node.name())
    try:
        _export(node, src, first, last, "exr", node.format())
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    args = ["ui", "--host", "Nuke", "--input", src, "--output_dir", out, "--outputs", "alpha", "fg", "--format", "exr",
            "--linear", "--fps", nuke.root().fps()]
    return start(t("CorridorKey: key {name}", name=node.name()), args, out, [src], lambda o: build_key(node, o, first))


def remove(node, mask, first, last, parent, lines=480, grow=8):
    out = ck2.new_folder(parent, node.name() + "_clean")
    src, masks = os.path.join(out, node.name()), os.path.join(out, "masks")
    try:
        _export(node, src, first, last, "exr", node.format())
        _export(mask, masks, first, last, "png", node.format())
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    args = ["remove", "--input", src, "--masks", masks, "--output", os.path.join(out, "clean"), "--linear",
            "--lines", lines, "--grow", grow]
    return start(t("CorridorKey: remove from {name}", name=node.name()), args, out, [src, masks],
                 lambda o: build_remove(node, o, first))


# ---------------------------------------------------------------- menu commands

def _parent():
    script = nuke.root().name()
    return os.path.dirname(script) if os.path.isfile(script) else os.path.expanduser("~")


def _ask(title, node, extra):
    """Panel with the frames (first-last), the output folder and `extra` (label, value); None = the artist pressed Cancel."""
    frames, folder = t("Frames"), t("Output folder")
    p = nuke.Panel(title)
    p.setWidth(460)
    p.addSingleLineInput(frames, "%d-%d" % (node.firstFrame(), node.lastFrame()))
    for label, value in extra:
        (p.addBooleanCheckBox if isinstance(value, bool) else p.addSingleLineInput)(label, value)
    p.addFilenameSearch(folder, _parent())
    if not p.show():
        return None
    m = re.match(r"^\s*(-?\d+)\s*-\s*(-?\d+)\s*$", p.value(frames))  # 1001-1240, also -5-20
    try:
        first, last = int(m.group(1)), int(m.group(2))
        values = [type(value)(p.value(label)) for label, value in extra]
    except (AttributeError, ValueError):
        raise ck2.Failed(t("Write the frames as first-last, for example 1001-1240, and whole numbers in the other fields."))
    if last < first:
        raise ck2.Failed(t("The last frame is before the first one."))
    return first, last, p.value(folder), values


def _command(fn):
    def wrapped():
        try:
            ck2.command()  # say so before a long export
            fn()
        except ck2.Failed as e:
            nuke.message(str(e))
        except RuntimeError as e:  # Nuke's own export: a missing frame, a full disk, Cancel
            if "ancel" not in str(e):
                nuke.message(t("CorridorKey: the export failed.") + "\n%s" % e)
    return wrapped


@_command
def key_selected():
    nodes = nuke.selectedNodes()
    if len(nodes) != 1:
        raise ck2.Failed(t("Select one node: the Read with the green or blue screen (or any node after it)."))
    a = _ask(t("CorridorKey: key {name}", name=nodes[0].name()), nodes[0], [])
    if a:
        key(nodes[0], a[0], a[1], a[2])


@_command
def remove_selected():
    nodes = nuke.selectedNodes()
    if len(nodes) not in (1, 2):
        raise ck2.Failed(t("Select the plate and the mask (for example a Read and a Roto), "
                           "or one node that has the plate in RGB and the mask in alpha. White = erase."))
    plate = next((n for n in nodes if n.Class() == "Read"), nodes[-1])
    mask = next((n for n in nodes if n is not plate), plate)
    a = _ask(t("CorridorKey: remove from {name}, mask {mask}", name=plate.name(), mask=mask.name()), plate,
             [(t("Working height (lines)"), 480), (t("Grow mask (pixels)"), 8)])
    if a:
        remove(plate, mask, a[0], a[1], a[2], a[3][0], a[3][1])
