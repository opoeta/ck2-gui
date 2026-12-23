// CorridorKey for After Effects: opens the selected footage layer in the CorridorKey app and puts the
// cutout that is sent back on top of it. Installed in "ScriptUI Panels", opened from the Window menu.
(function (host) {
    var windows = $.os.indexOf("Windows") === 0;
    var home = ($.getenv(windows ? "USERPROFILE" : "HOME") || Folder("~").fsName) + "/.ck2-gui";
    var dir = home + "/aftereffects";
    var STILLS = /\.(exr|png|jpe?g)$/i, MOVIES = /\.(mp4|mov|mkv|avi|mxf|m4v|webm|r3d|braw|crm)$/i;
    var job = null;  // the running one: {layer, started}

    new Folder(dir).create();  // ck2_texts.json and ck2_job.js are put above this code when the panel is installed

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
        if (!f.open("w") || !f.write(text) || !f.close())
            throw new Error(T("After Effects may not write files yet. Turn on Preferences > Scripting & Expressions > " +
                              "\"Allow Scripts to Write Files and Access Network\", then try again."));
    }

    function newFolder(parent, name) {
        var n = 1, d;
        name = name.replace(/[^\w\-]+/g, "_");
        do { d = new Folder(parent + "/CorridorKey/" + name + "_" + ("00" + n).slice(-3)); n++; } while (d.exists);
        if (!d.create()) throw new Error(T("Can't write in {folder}", { folder: parent }));
        return d;
    }

    // The app's language, as it was when the panel opened. Without the app, or its words: English.
    var lang = "en";
    try { lang = ck2Parse(read(home + "/cli.json")).language || "en"; } catch (e) { /* no app yet */ }

    function T(text, values) {
        return typeof ck2T === "undefined" ? text : ck2T(typeof ck2Texts === "undefined" ? null : ck2Texts, lang, text, values);
    }

    // ------------------------------------------------------------ key

    function selectedLayer() {
        var comp = app.project.activeItem;
        var layers = comp instanceof CompItem ? comp.selectedLayers : [];
        if (layers.length !== 1 || !(layers[0] instanceof AVLayer) || !(layers[0].source instanceof FootageItem) ||
                !(layers[0].source.mainSource instanceof FileSource))
            throw new Error(T("Select one footage layer (a video or an image sequence) in the timeline."));
        return layers[0];
    }

    function start() {
        if (typeof ck2Script === "undefined")
            throw new Error(T("A part of the plugin is missing: install it again from the CorridorKey app."));
        var layer = selectedLayer(), item = layer.source, src = item.mainSource, file = src.file, fps = item.frameRate;
        var cli = read(home + "/cli.json");
        if (!cli) throw new Error(T("CorridorKey not found: open the CorridorKey app once, then try again."));
        cli = ck2Parse(cli).cli;

        var args = ["ui", "--host", "After Effects"];
        if (MOVIES.test(file.name)) {
            args.push("--input", file.fsName);
        } else if (STILLS.test(file.name) && !src.isStill) {
            var inside = file.parent.getFiles(function (f) { return f instanceof File && STILLS.test(f.name); }).length;
            if (inside !== Math.round(item.duration * fps))
                throw new Error(T("The folder {folder} must contain only this image sequence.", { folder: file.parent.fsName }));
            args.push("--input", file.parent.fsName, "--fps", fps);
            if (/\.exr$/i.test(file.name)) args.push("--linear");
        } else {
            throw new Error(T("CorridorKey reads mp4, mov, mkv, avi, mxf, r3d, braw and EXR / PNG / JPG sequences, not {file}",
                              { file: file.displayName }));
        }
        if (!layer.timeRemapEnabled && layer.stretch === 100)  // nothing after the end of the layer is needed
            args.push("--frames", Math.max(1, Math.min(Math.round(item.duration * fps),
                                                       Math.ceil((layer.outPoint - layer.startTime) * fps - 0.001))));
        var parent = app.project.file ? app.project.file.parent : file.parent;
        var out = newFolder(parent.fsName, item.name.replace(/\.[^.]*$/, ""));
        args.push("--output_dir", out.fsName, "--outputs", "cutout");

        var old = ["exit.txt", "cancel.txt", "events.jsonl"];  // of the last run
        for (var i = 0; i < old.length; i++) new File(dir + "/" + old[i]).remove();
        var script = new File(dir + (windows ? "/job.cmd" : "/job.sh")).fsName;
        write(script, ck2Script(windows, cli, args));
        // callSystem waits for everything that shares its output, "start" included; these two let go of it.
        system.callSystem(windows
            ? "powershell -NoProfile -Command Start-Process -WindowStyle Hidden -WorkingDirectory '" +
              new Folder(dir).fsName.replace(/'/g, "''") + "' cmd '/c .\\job.cmd'"
            : "sh " + ck2Quote(false, script) + " >/dev/null 2>&1 &");
        job = { layer: layer, started: new Date().getTime() };
    }

    function place(cutout) {
        app.beginUndoGroup("CorridorKey");
        try {
            var item = app.project.importFile(new ImportOptions(new File(cutout)));
            item.mainSource.alphaMode = AlphaMode.STRAIGHT;
            try {
                var old = job.layer, rate = old.source.mainSource.conformFrameRate;
                if (rate) item.mainSource.conformFrameRate = rate;
                var top = old.duplicate();  // same trim, transform and effects, right above the original
                top.replaceSource(item, false);
                top.name = old.name + " key";
                top.audioEnabled = false;
                old.enabled = false;
            } catch (e) {
                throw new Error(T("The cutout is in the Project panel, but its layer couldn't be made: {error}", { error: e.message }));
            }
        } finally { app.endUndoGroup(); }
    }

    // ------------------------------------------------------------ panel

    var ui = host instanceof Panel ? host : new Window("palette", "CorridorKey", undefined, { resizeable: true });
    ui.orientation = "column";
    ui.alignChildren = ["fill", "top"];
    var READY = T("Select a video layer. The key is made in the CorridorKey window.");
    var go = ui.add("button", undefined, T("Key selected layer"));
    var bar = ui.add("progressbar", undefined, 0, 100);
    var info = ui.add("statictext", undefined, READY, { multiline: true });
    info.preferredSize = [240, 48];  // three lines: the texts of some languages are long
    var stop = ui.add("button", undefined, T("Cancel"));
    stop.enabled = false;

    function idle(text) {
        job = null;
        go.enabled = true;
        stop.enabled = false;
        bar.value = 0;
        info.text = text;
    }

    function guard(fn) {
        return function () {
            try { fn(); } catch (e) { idle(READY); alert(e.message, "CorridorKey"); }
        };
    }

    go.onClick = guard(function () {
        start();
        go.enabled = false;
        stop.enabled = true;
        info.text = T("Starting CorridorKey");
        app.scheduleTask("$.global.ck2Poll()", 700, false);
    });
    stop.onClick = guard(function () { write(dir + "/cancel.txt", "cancel"); info.text = T("Cancelling"); });

    $.global.ck2Poll = guard(function () {
        if (!job) return;
        var events = read(dir + "/events.jsonl"), s = ck2State(events, read(dir + "/exit.txt"));
        if (!s.ended) {
            if (!events && new Date().getTime() - job.started > 60000)
                throw new Error(T("CorridorKey didn't start. Open the CorridorKey app once, then try again."));
            if (s.total) bar.value = 100 * s.done / s.total;
            info.text = T(s.text);
            app.scheduleTask("$.global.ck2Poll()", 700, false);
            return;
        }
        if (s.error === "cancelled") return idle(T("Cancelled."));
        if (s.error) throw new Error(s.error);
        place(s.outputs.cutout);
        idle(T("Done: the keyed layer is above. The original was hidden."));
    });

    ui.onResizing = ui.onResize = function () { this.layout.resize(); };
    if (ui instanceof Window) { ui.center(); ui.show(); } else { ui.layout.layout(true); }
})(this);
