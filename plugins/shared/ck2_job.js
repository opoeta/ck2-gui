// Starts the CorridorKey command line from hosts whose JavaScript can't talk to a running program
// (After Effects, Premiere): a small script writes the JSON lines to events.jsonl and the exit code to
// exit.txt; creating cancel.txt cancels. Old syntax only: After Effects runs it as ExtendScript.

function ck2Quote(windows, s) {
    s = String(s);
    if (windows) return '"' + s.replace(/%/g, "%%").replace(/\\+$/, "$&$&") + '"';
    return "'" + s.replace(/'/g, "'\\''") + "'";
}

// The text in the app's language. texts: the content of ck2_texts.json; lang: "language" of ~/.ck2-gui/cli.json.
// English when there is no translation. values fill the {names}.
function ck2T(texts, lang, text, values) {
    var t = (texts && texts[lang] && texts[lang][text]) || text, k;
    for (k in values || {}) if (values.hasOwnProperty(k)) t = t.split("{" + k + "}").join(String(values[k]));
    return t;
}

// The text of job.cmd / job.sh. cli: the list from ~/.ck2-gui/cli.json. Everything happens in the script's own folder.
// The Windows one must be saved as job.cmd. title: what its window says (Premiere shows it).
function ck2Script(windows, cli, args, title) {
    var all = cli.concat(args), words = [], i;
    for (i = 0; i < all.length; i++) words.push(ck2Quote(windows, all[i]));
    if (!windows) return [
        "#!/bin/sh",
        'cd "$(dirname "$0")" || exit 1',
        "rm -f exit.txt cancel.txt events.jsonl",
        "{ while [ ! -e exit.txt ]; do if [ -e cancel.txt ]; then echo cancel; break; fi; sleep 1; done; } | \\",
        "{ " + words.join(" ") + " >events.jsonl 2>&1; echo $? >exit.txt; }",
        ""].join("\n");
    return [
        "@echo off",
        "chcp 65001 >nul",
        'cd /d "%~dp0"',
        'if "%1"=="wait" goto wait',
        'if "%1"=="run" goto run',
        "title " + (title || "CorridorKey is working, this window closes by itself").replace(/[&|<>^%"]/g, " "),
        "del exit.txt cancel.txt events.jsonl 2>nul",
        "cmd /c .\\job.cmd wait | cmd /c .\\job.cmd run",
        "exit",
        ":run",
        words.join(" ") + " >events.jsonl 2>&1",
        ">exit.txt echo %errorlevel%",
        "exit /b",
        ":wait",
        "if exist exit.txt exit /b",
        "if exist cancel.txt echo cancel& exit /b",
        "ping -n 2 127.0.0.1 >nul",
        "goto wait",
        ""].join("\r\n");
}

function ck2Parse(text) {
    if (typeof JSON !== "undefined" && JSON.parse) return JSON.parse(text);
    // ExtendScript has no JSON: only evaluate what is nothing but JSON (the check of the public-domain json2.js).
    if (/^[\],:{}\s]*$/.test(text.replace(/\\(?:["\\\/bfnrt]|u[0-9a-fA-F]{4})/g, "@")
            .replace(/"[^"\\\n\r]*"|true|false|null|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?/g, "]")
            .replace(/(?:^|:|,)(?:\s*\[)+/g, ""))) return eval("(" + text + ")");
    throw new Error("not JSON");
}

// For the bar. While total is 0 (unknown) it goes back and forth: these bars have no busy look of their own.
function ck2Percent(s) {
    if (s.total) return 100 * s.done / s.total;
    var t = new Date().getTime() % 4000 / 2000;
    return 100 * (t > 1 ? 2 - t : t);
}

// What the files say now. exit: the text of exit.txt, or "" while it runs.
function ck2State(events, exit) {
    var s = { done: 0, total: 1, text: "Starting CorridorKey", outputs: null, error: "", ended: exit !== "" };
    var lines = events.split("\n"), tail = [], i, e;
    for (i = 0; i < lines.length - 1; i++) {  // the last one may be half written
        try { e = ck2Parse(lines[i]); } catch (x) { e = { event: "log", text: lines[i] }; }
        if (e.event === "progress") { s.done = e.done; s.total = e.total; }
        else if (e.event === "done") s.outputs = e.outputs;
        else if (e.event === "error") s.error = e.message;
        else if (e.event === "log") { s.text = e.text; tail.push(e.text); }
    }
    if (s.ended && !s.outputs && !s.error)
        s.error = "CorridorKey ended with code " + parseInt(exit, 10) + "\n" + tail.slice(-8).join("\n");
    return s;
}

if (typeof module !== "undefined") module.exports = { script: ck2Script, state: ck2State, percent: ck2Percent, parse: ck2Parse, t: ck2T };
