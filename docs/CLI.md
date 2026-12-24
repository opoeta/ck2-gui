# Command line for other programs

The app's work without its window: for Lastro, the host plugins in `plugins/`, render farms and scripts.
Nothing listens on the network. Your program starts one process per job, reads lines, waits for the exit code.

## Find it

The app writes `~/.ck2-gui/cli.json` (`%USERPROFILE%\.ck2-gui\cli.json`) each time it starts:

```json
{"cli": ["C:\\...\\ck2-task.exe", "--cli"], "contract": 1, "version": "0.4.0", "language": "pt_BR"}
```

`language` is the app's language (`en`, `pt_BR`, `es`, `fr`, `de`, `it`, `ja`, `zh_CN`, `ko`), for a plugin
that wants to show its own texts in it. It may be missing or empty.

`cli` is the start of the command, as a list: pass it to the system as separate arguments, not through a
shell. If the file is missing, the app isn't installed or was never opened. Refuse a `contract` that is
higher than the one you know; new commands, options, events and fields don't raise it, so ignore what you
don't know.

## Commands

| Command | Needs | Does |
|---|---|---|
| `info` | – | Versions, graphics card, `problem` (why it can't run yet, or null), which extra models are installed |
| `key` | `--input`, `--output_dir` | Keys one clip. Options: `--outputs alpha fg cutout checker`, `--format video\|exr`, `--hint_first`, `--hint_video`, `--hint_quality` (0 to 1, default 0.95), `--despill`, `--fps`, `--linear`, `--window 80\|48\|24\|8\|1` (default: by free memory), `--low_vram`, `--shared_vram`, `--frames` |
| `remove` | `--input`, `--masks`, `--output` | Paints an object out. `--masks` is a folder with one PNG per frame, white = erase. Options: `--method propainter\|minimax`, `--lines`, `--grow`, `--linear` |
| `train` | `--original`, `--finished`, `--model` | TuNet: learns the change from one side to the other. Runs until `cancel`, which saves and ends with `done`. `progress` has `total` 0 and a `loss`. Starts again from the model if the folder has one. Options: `--resolution`, `--size`, `--batch_size`, `--flip`, `--affine`, `--gamma` |
| `apply` | `--model`, `--input` | TuNet: runs the model on a clip. Option: `--output` |
| `export` | `--model`, `--to nuke\|flame` | TuNet: writes the model for Nuke (`.pt` + `.nk`) or Flame (`.onnx` + `.json`) |
| `ui` | `--input`, `--output_dir` | Opens the app's window for one clip and waits. `--input` can also be **one picture** (PNG, JPG or EXR): then `--hint` takes its matte (PNG, white = keep), and each output is a 16-bit sRGB PNG with straight alpha. `--host` is your program's name (shown in the window, which then offers **Key and send** and **Send the finished result**), `--frames`, `--fps`, `--linear`, `--format` and `--outputs` (default `cutout`) as in `key`. Ends with `done` when the result is sent back, by the person or by itself after a key that ended well (`outputs` has at least what you asked for; if the person used the fine adjust, the paths are of the adjusted files, `…_refined`), or with `cancelled` (exit code 3) when they close the window |
| `plugins` | none | Installs the plugins of every program found (`--install nuke premiere …` for some of them). `outputs` says `current` or `pending` (Premiere: open the `.ccx`). A `log` line with a `command` needs an administrator. `--export <folder>` only writes `CorridorKey.jsx` and `CorridorKey.ccx` |

The `cutout` of `key` is RGBA with straight (not premultiplied) alpha; as EXR its colours are linear, as a video they
have the clip's own curve. The `train` options that only the window has (learning rate, loss…) keep their defaults.

`--input` is a video file or a folder of frames. `key` also takes camera RAW (R3D, BRAW, ARRIRAW, DNG, MXF) when DaVinci Resolve Studio is open, and R3D and BRAW without it when `ck2-raw` is installed: a movie of the whole clip is first made in `out_<clip>` next to it. `<command> --help` lists everything. `--output_dir` is
written to directly: use a new folder per job, same-named files in it are replaced. `remove` never
overwrites.

## What you get back

One JSON object per line on stdout (UTF-8), nothing else:

```
{"event": "log", "text": "Loading CorridorKey v2 …"}
{"event": "progress", "done": 3, "total": 10}
{"event": "done", "outputs": {"alpha": "D:\\out\\clip_alpha.mp4", "fg": "D:\\out\\clip_fg.mp4"}}
{"event": "error", "message": "CorridorKey isn't ready: …"}
```

The last line is always `done` or `error`. `progress` with `total` 0 means unknown; `done` counts what is finished. In `ui`, `progress` and `log` follow the window's run (0 of 1 while nothing runs).

| Exit code | |
|---|---|
| 0 | done |
| 1 | failed, see the `error` line |
| 2 | wrong arguments |
| 3 | cancelled |

**Cancel:** write `cancel` and a newline to stdin. The whole process tree stops; half-written files can
remain in the output folder. Keep stdin open (or closed) otherwise; nothing else is read from it.

**One at a time:** a key uses nearly the whole graphics card. Queue the jobs.

## Example (Rust, as in Lastro)

```rust
let mut child = platform::hidden(Command::new(&cli[0]).args(&cli[1..])
    .args(["key", "--input", clip, "--output_dir", dir, "--outputs", "alpha", "fg"]))
    .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
for line in BufReader::new(child.stdout.take().unwrap()).lines() {
    let ev: serde_json::Value = serde_json::from_str(&line?)?;
    match ev["event"].as_str() {
        Some("progress") => job.progress(ev["done"].as_u64(), ev["total"].as_u64()),
        Some("done") => job.outputs(&ev["outputs"]),
        Some("error") => job.fail(ev["message"].as_str()),
        _ => {} // log lines, and events added later
    }
}
// To cancel, from another thread: child.stdin.write_all(b"cancel\n")
```
