// CorridorKey for Premiere (UXP): opens the clip selected in the timeline in the CorridorKey app and puts
// the cutout that is sent back on a video track above it. UXP can't start a program with arguments, only open a file with the
// user's consent, so it opens a small script (job.cmd / run.command) in ~/.ck2-gui/premiere.
const fs = require("fs");
const os = require("os");
const { shell } = require("uxp");
const ppro = require("premierepro");
const ck2 = require("./ck2_job.js");
const texts = require("./ck2_texts.js");

const windows = os.platform().startsWith("win");
const home = os.homedir().replace(/\\/g, "/") + "/.ck2-gui";
const dir = home + "/premiere";
const MOVIES = /\.(mp4|mov|mkv|avi|mxf|m4v|webm|r3d|braw|crm)$/i;
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const read = async (path) => { try { return await fs.readFile(path, { encoding: "utf-8" }); } catch (e) { return ""; } };
const same = (a, b) => a.replace(/\\/g, "/").toLowerCase() === b.replace(/\\/g, "/").toLowerCase();
let lang = "en";  // the app's language, read when the panel opens
const T = (text, values) => ck2.t(texts, lang, text, values);

async function selectedClip() {
  const project = await ppro.Project.getActiveProject();
  const sequence = project && await project.getActiveSequence();
  const items = sequence ? await (await sequence.getSelection()).getTrackItems() : [];
  for (const item of items) {
    if (!item.createAddVideoTransitionAction) continue;  // the linked audio is selected too
    const clip = ppro.ClipProjectItem.cast(await item.getProjectItem());
    const path = clip && await clip.getMediaFilePath();
    if (!path || !MOVIES.test(path)) continue;
    if (await item.getSpeed() !== 1 || await item.isSpeedReversed())
      throw new Error(T("Clips with a changed speed aren't supported: nest the clip or render it first."));
    return { project, sequence, item, clip, path };
  }
  throw new Error(T("Select one video clip in the timeline."));
}

async function framesNeeded(clip, item) {
  try {  // nothing after the clip's out point is needed
    const rate = await (await clip.getFootageInterpretation()).getFrameRate();
    return ["--frames", Math.max(1, Math.ceil((await item.getOutPoint()).seconds * rate - 0.001))];
  } catch (e) {
    return [];
  }
}

async function newFolder(path) {
  const parent = path.slice(0, path.lastIndexOf("/")) + "/CorridorKey";
  const name = path.slice(path.lastIndexOf("/") + 1).replace(/\.[^.]*$/, "").replace(/[^\w-]+/g, "_");
  try { await fs.mkdir(parent); } catch (e) { /* it exists, or the next one says why not */ }
  const used = await fs.readdir(parent);
  let n = 1;
  const next = () => name + "_" + String(n).padStart(3, "0");
  while (used.includes(next())) n++;
  await fs.mkdir(parent + "/" + next());
  return parent + "/" + next();
}

async function run(args) {
  const cli = await read(home + "/cli.json");
  if (!cli) throw new Error(T("CorridorKey not found: open the CorridorKey app once, then try again."));
  for (const f of ["exit.txt", "cancel.txt", "events.jsonl"])
    try { await fs.unlink(dir + "/" + f); } catch (e) { /* not there */ }
  await fs.writeFile(dir + (windows ? "/job.cmd" : "/job.sh"),
                     ck2.script(windows, ck2.parse(cli).cli, args, T("CorridorKey is working, this window closes by itself")),
                     { encoding: "utf-8" });
  const file = windows ? (dir + "/job.cmd").replace(/\//g, "\\") : dir + "/run.command";
  const problem = await shell.openPath(file, T("CorridorKey runs on this computer to key the clip."));
  if (problem) throw new Error(T("Premiere didn't start CorridorKey: {problem}", { problem }));
  const started = Date.now();
  for (;;) {
    await sleep(700);
    const events = await read(dir + "/events.jsonl");
    const s = ck2.state(events, await read(dir + "/exit.txt"));
    if (s.total) $("bar").value = 100 * s.done / s.total;
    $("info").textContent = T(s.text);
    if (s.ended && s.error) throw new Error(s.error);
    if (s.ended) return s.outputs;
    if (!events && Date.now() - started > 60000)
      throw new Error(T("CorridorKey didn't start. Allow it when Premiere asks, then try again."));
  }
}

async function importFile(project, path) {
  const bin = await project.getRootItem();
  if (!await project.importFiles([path], true, bin, false)) throw new Error(T("Premiere couldn't import {file}", { file: path }));
  for (const item of await bin.getItems()) {
    const clip = ppro.ClipProjectItem.cast(item);
    if (clip && same(await clip.getMediaFilePath() || "", path)) return { item, clip };
  }
  throw new Error(T("The cutout was imported, but not found in the project: {file}", { file: path }));
}

async function place({ project, sequence, item }, path) {
  const made = await importFile(project, path);
  const start = await item.getStartTime(), end = await item.getEndTime();
  const from = await item.getInPoint(), to = await item.getOutPoint();
  const count = await sequence.getVideoTrackCount();
  let track = await item.getTrackIndex() + 1;
  for (; track < count; track++) {
    let free = true;
    for (const other of (await sequence.getVideoTrack(track)).getTrackItems(ppro.Constants.TrackItemType.CLIP, false))
      if ((await other.getStartTime()).seconds < end.seconds && (await other.getEndTime()).seconds > start.seconds)
        free = false;
    if (free) break;
  }
  const editor = ppro.SequenceEditor.getEditor(sequence);
  const act = (make) => project.lockedAccess(() =>
    project.executeTransaction((all) => all.addAction(make()), "CorridorKey"));
  act(() => made.clip.createSetInOutPointsAction(from, to));
  act(() => track < count ? editor.createOverwriteItemAction(made.item, start, track, 0)
                          : editor.createInsertProjectItemAction(made.item, start, track, 0, true));  // makes the track
  act(() => item.createSetDisabledAction(true));  // or the green screen shows through the cutout
  return track + 1;  // as Premiere numbers it: V2 is right above V1
}

async function key() {
  $("go").disabled = true;
  $("stop").disabled = false;
  try {
    const target = await selectedClip();
    const out = await newFolder(target.path.replace(/\\/g, "/"));
    const outputs = await run(["ui", "--host", "Premiere", "--input", target.path, "--output_dir", out, "--outputs", "cutout",
                               ...await framesNeeded(target.clip, target.item)]);
    const n = await place(target, outputs.cutout);
    $("info").textContent = T("Done: the cutout is on track V{n}. The original clip was disabled.", { n });
  } catch (e) {
    $("info").textContent = e.message === "cancelled" ? T("Cancelled.") : T("Problem: {problem}", { problem: e.message });
  }
  $("bar").value = 0;
  $("go").disabled = false;
  $("stop").disabled = true;
}

document.addEventListener("DOMContentLoaded", async () => {
  try { lang = ck2.parse(await read(home + "/cli.json")).language || "en"; } catch (e) { /* no app yet: English */ }
  $("go").textContent = T("Key selected clip");
  $("stop").textContent = T("Cancel");
  $("info").textContent = T("Opens the CorridorKey window. Premiere asks for permission to open the command file; " +
                            "a terminal window stays open until the end.");
  $("go").addEventListener("click", key);
  $("stop").addEventListener("click", () => fs.writeFile(dir + "/cancel.txt", "cancel", { encoding: "utf-8" }));
});
