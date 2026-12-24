// CorridorKey for Photoshop: sends the selected layer, or the whole picture, to the CorridorKey app and puts the
// cutout that is sent back above it. A script, run from File > Scripts. Photoshop waits until the app is done.
// ck2_texts.json and ck2_job.js are put above this code when it is installed. Only ASCII in this file.
(function () {
    var windows = $.os.indexOf("Windows") === 0;
    var home = ($.getenv(windows ? "USERPROFILE" : "HOME") || Folder("~").fsName) + "/.ck2-gui";
    var dir = home + "/photoshop";
    var SRGB = "sRGB IEC61966-2.1";
    var opened = [];  // our own temporary documents
    var lang = "en";
    try { lang = ck2Parse(read(home + "/cli.json")).language || "en"; } catch (e) { /* no app yet: English */ }

    function T(text, values) {
        return typeof ck2T === "undefined" ? text : ck2T(typeof ck2Texts === "undefined" ? null : ck2Texts, lang, text, values);
    }

    // ------------------------------------------------------------ files

    function read(path) {
        var f = new File(path), text = "";
        f.encoding = "UTF-8";
        f.lineFeed = "Unix";
        if (f.exists && f.open("r")) { text = f.read(); f.close(); }
        return text;
    }

    function write(path, text) {
        var f = new File(path);
        f.encoding = "UTF-8";
        f.lineFeed = "Unix";  // the text already has the right line ends
        if (!f.open("w") || !f.write(text) || !f.close()) throw new Error(T("Can't write in {folder}", { folder: dir }));
    }

    function newFolder() {
        var n = 1, d;
        do { d = new Folder(dir + "/work_" + ("00" + n).slice(-3)); n++; } while (d.exists);
        if (!d.create()) throw new Error(T("Can't write in {folder}", { folder: dir }));
        return d;
    }

    function removeFolder(folder) {  // only ever a folder that newFolder() made
        var inside = folder.getFiles(), i;
        for (i = 0; i < inside.length; i++) if (inside[i] instanceof Folder) removeFolder(inside[i]); else inside[i].remove();
        folder.remove();
    }

    // ------------------------------------------------------------ Photoshop

    function id(name) { return stringIDToTypeID(name); }

    function temporary(doc) { opened.push(doc); return doc; }

    function hasSelection(doc) {
        try { return !!doc.selection.bounds; } catch (e) { return false; }  // it throws when nothing is selected
    }

    // The visible pixels of the active layer become the selection.
    function selectPixels() {
        var d = new ActionDescriptor(), to = new ActionReference(), from = new ActionReference();
        to.putProperty(id("channel"), id("selection"));
        from.putEnumerated(id("channel"), id("channel"), id("transparencyEnum"));
        d.putReference(id("null"), to);
        d.putReference(id("to"), from);
        executeAction(id("set"), d, DialogModes.NO);
    }

    function maskFromSelection() {
        var d = new ActionDescriptor(), at = new ActionReference();
        d.putClass(id("new"), id("channel"));
        at.putEnumerated(id("channel"), id("channel"), id("mask"));
        d.putReference(id("at"), at);
        d.putEnumerated(id("using"), id("userMaskEnabled"), id("revealSelection"));
        executeAction(id("make"), d, DialogModes.NO);
    }

    // Photoshop's script objects can't save OpenEXR: this is its own Save command, recorded.
    function saveExr(file) {
        var d = new ActionDescriptor(), as = new ActionDescriptor();
        as.putInteger(id("bitDepth"), 32);
        as.putInteger(id("compression"), 2);  // ZIP
        as.putInteger(id("alphaChannelOptions"), 1);
        d.putObject(id("as"), charIDToTypeID("EXRf"), as);
        d.putPath(id("in"), file);
        d.putBoolean(id("copy"), true);
        executeAction(id("save"), d, DialogModes.NO);
    }

    function savePng(doc, file) { doc.saveAs(file, new PNGSaveOptions(), true, Extension.LOWERCASE); }

    function toSrgb(doc) {
        if (doc.mode !== DocumentMode.RGB) doc.changeMode(ChangeMode.RGB);
        doc.convertProfile(SRGB, Intent.RELATIVECOLORIMETRIC, true, true);
    }

    // The colours of doc, so that a layer goes over unchanged.
    function likeDocument(result, doc) {
        result.colorProfileName = SRGB;  // the app's PNG doesn't name it
        result.bitsPerChannel = doc.bitsPerChannel;
        if (doc.mode === DocumentMode.LAB) return result.changeMode(ChangeMode.LAB);
        if (doc.mode === DocumentMode.CMYK) result.changeMode(ChangeMode.CMYK);
        if (doc.mode === DocumentMode.GRAYSCALE) result.changeMode(ChangeMode.GRAYSCALE);
        // Photoshop shows a document without a profile in the working space of its mode.
        var working = doc.mode === DocumentMode.CMYK ? "Working CMYK" : doc.mode === DocumentMode.GRAYSCALE ? "Working Gray" : "Working RGB";
        result.convertProfile(doc.colorProfileType === ColorProfile.NONE ? working : doc.colorProfileName,
                              Intent.RELATIVECOLORIMETRIC, true, true);
    }

    // Only the active layer (or group) stays visible, as it is without blending.
    function isolate(doc) {
        var node = doc.activeLayer, i, all;
        if (node.typename === "ArtLayer" && node.grouped) node.grouped = false;  // clipped to a layer that gets hidden
        for (; node.typename !== "Document"; node = node.parent) {
            all = node.parent.layers;
            for (i = 0; i < all.length; i++) if (all[i] !== node && all[i].id !== node.id) all[i].visible = false;
            node.visible = true;
            if (node.isBackgroundLayer) continue;
            node.opacity = 100;
            if (node.typename === "ArtLayer") node.blendMode = BlendMode.NORMAL;
        }
    }

    function put(layer, doc) {  // a copy of layer into doc, at the same place
        var from = layer.bounds, copy, at;
        app.activeDocument = layer.parent;
        copy = layer.duplicate(doc, ElementPlacement.PLACEATBEGINNING);
        app.activeDocument = doc;
        at = copy.bounds;
        if (at[0] - from[0] || at[1] - from[1]) copy.translate(from[0] - at[0], from[1] - at[1]);
        doc.activeLayer = copy;
        return copy;
    }

    // ------------------------------------------------------------ dialog

    function ask(doc) {
        var deep = doc.bitsPerChannel === BitsPerChannelType.THIRTYTWO;
        var w = new Window("dialog", "CorridorKey");
        w.alignChildren = "fill";
        var from = w.add("panel", undefined, T("What to key"));
        from.alignChildren = "left";
        var layer = from.add("radiobutton", undefined, T("The selected layer"));
        from.add("radiobutton", undefined, T("The whole picture, as you see it"));
        layer.value = true;
        var hint = from.add("checkbox", undefined, T("Use the selection as a hint (it must follow the outline of what stays)"));
        hint.enabled = hasSelection(doc) && !deep;
        var to = w.add("panel", undefined, T("What comes back"));
        to.alignChildren = "left";
        var cutout = to.add("radiobutton", undefined, T("A new layer with the cutout"));
        var mask = to.add("radiobutton", undefined, T("A mask on a copy of the layer"));
        cutout.value = !deep;
        mask.value = deep;
        cutout.enabled = !deep;
        if (deep) to.add("statictext", undefined, T("In 32 bits the result is a mask, so that no brightness is lost."));
        var row = w.add("group");
        row.alignment = "right";
        row.add("button", undefined, T("Cancel"), { name: "cancel" });
        row.add("button", undefined, T("Key"), { name: "ok" });
        if (w.show() !== 1) return null;
        return { layer: layer.value, hint: hint.enabled && hint.value, mask: mask.value, deep: deep };
    }

    // ------------------------------------------------------------ key

    // Writes what the app needs into folder. {plate: the picked pixels in their own depth and profile, args}
    function send(doc, want, folder, name) {
        var before = doc.activeHistoryState, work, sent, hint, top;
        var input = new File(folder.fsName + "/" + name + (want.deep ? ".exr" : ".png")), args = ["--input", input.fsName];
        try {
            if (want.hint) doc.selection.store(doc.channels.add());
            work = temporary(doc.duplicate("CorridorKey", false));
        } finally {
            app.activeDocument = doc;
            if (want.hint) doc.activeHistoryState = before;  // without our channel, and with the selection
        }
        app.activeDocument = work;
        if (want.hint) {
            hint = temporary(work.duplicate("CorridorKey hint", true));
            hint.flatten();
            toSrgb(hint);
            var white = new SolidColor(), black = new SolidColor();
            white.rgb.red = white.rgb.green = white.rgb.blue = 255;
            black.rgb.red = black.rgb.green = black.rgb.blue = 0;
            hint.selection.selectAll();
            hint.selection.fill(black);
            hint.selection.load(hint.channels[hint.channels.length - 1]);
            hint.selection.fill(white);
            hint.selection.deselect();
            hint.channels[hint.channels.length - 1].remove();
            savePng(hint, new File(folder.fsName + "/" + name + "_hint.png"));
            args.push("--hint", new File(folder.fsName + "/" + name + "_hint.png").fsName);
            app.activeDocument = work;
            work.channels[work.channels.length - 1].remove();
        }
        if (want.layer) isolate(work);
        top = work.artLayers.add();  // an empty one: with a single visible layer there is nothing to merge
        top.move(work, ElementPlacement.PLACEATBEGINNING);
        work.mergeVisibleLayers();
        sent = temporary(work.duplicate("CorridorKey input", true));
        sent.flatten();
        toSrgb(sent);
        if (want.deep) { saveExr(input); args.push("--linear"); } else savePng(sent, input);
        app.activeDocument = doc;
        return { plate: work, args: args };
    }

    // Runs the app until it ends. Its outputs, or null when it was cancelled.
    function run(args) {
        var old = ["exit.txt", "cancel.txt", "events.jsonl"], i, s, events, asked = false, started = new Date().getTime();
        for (i = 0; i < old.length; i++) new File(dir + "/" + old[i]).remove();
        var script = dir + (windows ? "/job.cmd" : "/job.sh");
        write(script, ck2Script(windows, ck2Parse(read(home + "/cli.json")).cli, args,
                                T("CorridorKey is working, this window closes by itself")));
        // Both open a small command window. run.command is there because a script can't make a file executable.
        var opens = new File(windows ? script : dir + "/run.command").execute();
        for (;;) {
            $.sleep(500);
            events = read(dir + "/events.jsonl");
            s = ck2State(events, read(dir + "/exit.txt"));
            if (s.ended) break;
            if (!opens || (!events && new Date().getTime() - started > 60000))
                throw new Error(T("CorridorKey didn't start. Open the CorridorKey app once, then try again."));
            app.changeProgressText(T(asked ? "Cancelling" : s.text));
            if (!app.updateProgress(Math.round(ck2Percent(s)), 100) && !asked) {
                asked = true;
                write(dir + "/cancel.txt", "cancel");
            }
        }
        if (s.error === "cancelled") return null;
        if (s.error) throw new Error(s.error);
        return s.outputs;
    }

    function place(doc, layer, want, plate, file) {
        var picked = plate.activeLayer, result = temporary(app.open(new File(file))), cutout, made;
        likeDocument(result, doc);
        cutout = put(result.activeLayer, plate);
        if (want.mask) {
            selectPixels();
            cutout.remove();
            if (picked.isBackgroundLayer) picked.isBackgroundLayer = false;  // a background can't have a mask
            plate.activeLayer = picked;
            maskFromSelection();
            made = put(picked, doc);
        } else {
            if (!picked.isBackgroundLayer) {  // what was transparent stays transparent
                plate.activeLayer = picked;
                selectPixels();
                plate.selection.invert();
                plate.activeLayer = cutout;
                if (hasSelection(plate)) plate.selection.clear();
                plate.selection.deselect();
            }
            made = put(cutout, doc);
        }
        made.name = (want.layer ? layer.name : doc.name) + " key";
        if (want.layer) {
            made.move(layer, ElementPlacement.PLACEBEFORE);
            layer.visible = false;  // or the green screen shows through the cutout
        }
    }

    function main() {
        if (!app.documents.length) throw new Error(T("Open a picture in Photoshop first."));
        if (typeof ck2Script === "undefined")
            throw new Error(T("A part of the plugin is missing: install it again from the CorridorKey app."));
        if (!read(home + "/cli.json")) throw new Error(T("CorridorKey not found: open the CorridorKey app once, then try again."));
        var doc = app.activeDocument, layer = doc.activeLayer, dialogs = app.displayDialogs;
        if (doc.mode !== DocumentMode.RGB && doc.mode !== DocumentMode.CMYK && doc.mode !== DocumentMode.LAB &&
                doc.mode !== DocumentMode.GRAYSCALE)
            throw new Error(T("This colour mode has no layers. Choose Image > Mode > RGB Color, then try again."));
        var want = ask(doc);
        if (!want) return;
        var folder = newFolder(), keep = false, problem = null;
        app.displayDialogs = DialogModes.NO;
        try {
            var name = doc.name.replace(/\.[^.]*$/, "").replace(/[^\w\-]+/g, "_") || "picture";
            var sent = send(doc, want, folder, name), outputs = null;
            var args = ["ui", "--host", "Photoshop"].concat(sent.args, ["--output_dir", folder.fsName + (windows ? "\\out" : "/out"),
                                                                        "--outputs", "cutout"]);
            $.global.ck2Run = function () {  // doForcedProgress takes the name of what it runs, not a function
                try { outputs = run(args); } catch (e) { problem = e; }
            };
            app.doForcedProgress(T("Starting CorridorKey"), "$.global.ck2Run()");
            if (problem) throw problem;
            if (outputs) {
                try {
                    place(doc, layer, want, sent.plate, outputs.cutout);
                } catch (e) {
                    keep = true;
                    throw new Error(T("The cutout is in {folder}, but Photoshop couldn't place it: {error}",
                                      { folder: new File(outputs.cutout).parent.fsName, error: e.message }));
                }
            }
        } finally {
            for (var i = opened.length - 1; i >= 0; i--) opened[i].close(SaveOptions.DONOTSAVECHANGES);
            app.activeDocument = doc;
            app.displayDialogs = dialogs;
            if (!keep) removeFolder(folder);
        }
    }

    try { main(); } catch (e) { alert(e.message, "CorridorKey"); }
})();
