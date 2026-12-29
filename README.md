# CorridorKey 2.0 GUI (Windows, Linux, macOS)

A PySide6 front-end and installer for CorridorKey 2.0. It has three engines:

| | Windows / Linux (NVIDIA) | macOS: Apple GPU (default) | macOS: MLX port |
|---|---|---|---|
| Engine | official [CorridorKey2.0](https://github.com/nikopueringer/CorridorKey2.0) | the same official engine, run on the Apple GPU through `ck2/apple_gpu.py` | community [corridorkey-v2-mlx](https://github.com/peterteravskis/corridorkey-v2-mlx) |
| Resolution | native, any size | native, any size | ≈1280×720 / ≈1536×1024 only (1080p+ is scaled down) |
| Outputs | video or scene-linear EXR | video or scene-linear EXR | video or 16-bit PNG |
| Speed / memory | fastest | about 1.5× slower than MLX, and uses more memory | fastest on a Mac |

`apple_gpu.py` doesn't modify the official engine. It redirects its `torch.cuda` /
`.cuda()` / `autocast("cuda")` calls to PyTorch MPS when it starts, and ops that MPS
lacks fall back to the CPU. This needs macOS 14 or newer on Apple Silicon. You pick
the Mac engine in Settings (the app restarts to switch). Intel Macs can't run either one.

### Graphics cards

The Settings screen finds the card and installs PyTorch for it. Every card gets the newest PyTorch that its maker supports:

| Card | PyTorch | Tested |
|---|---|---|
| NVIDIA RTX, GTX 16 | 2.16 (CUDA 13.2) | yes, on Windows and Linux (WSL) |
| NVIDIA GTX 900 / 1000 | 2.14.1 (CUDA 12.6) | packages only |
| AMD Radeon | 2.14.1 on Linux (ROCm 7.14), 2.9.1 on Windows (AMD's own build) | packages only |
| Intel Arc / Core Ultra | 2.16 (XPU) | packages only. An older UHD 770 fails, and PyTorch doesn't support it |
| Apple Silicon, macOS 14+ | 2.16 (MPS) | packages only |
| none (processor) | 2.16 | very slow |

## Install

Download the file for your system from the
[releases page](https://github.com/opoeta/ck2-gui/releases):

| System | File | How |
|---|---|---|
| Windows 10/11 | `CK2-Setup-<version>.exe` | Run it. If Windows shows "Windows protected your PC", click **More info → Run anyway** (the installer isn't code-signed). |
| Linux (Rocky 8 or newer, Ubuntu 20.04+, Fedora, Arch, Gentoo, …) | `CK2-<version>-x86_64.AppImage` | Make it executable (`chmod +x CK2-*.AppImage`, or Properties → Allow executing), then double-click. If it says FUSE is missing, run it with `--appimage-extract-and-run`. |
| macOS 14+ on Apple Silicon | `CK2-<version>-macOS-arm64.dmg` | Drag **CorridorKey 2.0** to Applications. The first time, macOS blocks it because it isn't notarized: open **System Settings → Privacy & Security** and click **Open Anyway**. |

The app looks for a new version on that page once a day and says so at the bottom of the window; **Settings → Updates**
has the switch, **Check now** and **Update**. It downloads the file only when you press Update, compares it with the
SHA-256 GitHub publishes, and installs it when no work is running: on Windows the app closes and opens again, on
Linux the AppImage is replaced, on a Mac the `.dmg` opens for you to drag. Settings, projects, engine and models stay.

You need your card's driver (Windows/Linux). Nothing else: Python, uv and ffmpeg are inside
the app. The Windows installer named `-full` (with its `.bin` files next to it) also carries
PyTorch and the other Python packages. CorridorKey itself and its model files always come from
their authors, because their licence doesn't let this app include them.

In the app, go to **Settings** (the gear in the rail on the left) and press **Install / repair everything**. That downloads
CorridorKey 2.0, PyTorch, the model weights and the optional parts (about 12 GB in total). It first shows the licences of
the fills that **Remove** can make with AI, for non-commercial work only: you can install without them. Then use **Key**.
On a Mac, check the **Mac engine** in Settings first.

### The window

A rail on the left switches between the screens: **Key**, **Mask**, **Remove**, **Train** and
**Settings** (Ctrl+1 to Ctrl+6; Ctrl+2 and Ctrl+3 both open Mask). The bar at the bottom shows the engine, the card and the newest line of
the **Log**; Ctrl+L opens it.

**Key** has the clips on the left, the viewer in the middle and the inspector on the right:

- Drag clips in, or press Ctrl+O (files) or Ctrl+Shift+O (a folder).
- The viewer shows the input, the hint and every output as **Single**, **Curtain** (drag the line) or
  **Side by side** (keys 1, 2, 3), over a checkerboard, black, white, a colour or an image. Space plays,
  ← and → step, Home and End jump, F fits the picture.
- A camera RAW clip (R3D, BRAW, when `ck2-raw` is installed) first asks which part to convert, in which size
  and color. Each choice gets its own file, so a conversion made before is used again. **Choose the part…** in
  the inspector picks another one.
- A keyed clip whose settings changed afterwards says **Settings changed** until it is keyed again.
- Sliders: ← and → step, Shift goes in big steps, Ctrl in fine ones, a double-click restores the default. The
  wheel only changes the control you clicked. Numbers take a comma or a point.
- **Test this frame** (T) keys only the frame shown, in a temporary folder. The clip's outputs and its
  state in the queue stay as they are. The frame is keyed alone, without its neighbours, so edges can
  flicker less in the real run than the test suggests.
- **Test 3 frames** (Shift+T) keys three marked frames in one run and shows them together (**Three**; 1, 2 and 3
  choose the big one). Open **Test frames** in the fine adjust and drag 1, 2 and 3 on the timeline, or press
  Shift+1, 2 or 3 to put one at the current frame. Each clip keeps its own.
- The inspector has three tabs: **Keyer** (hint, GPU memory, range, camera RAW), **Fine adjust** and **Output**.
  **Delivery** below them has the format, the folder and **Key all clips** (Ctrl+Enter; Esc stops).
- **Fine adjust** changes a finished key without the AI: despill (green or blue screen), edge, black and white
  point, gamma, specks, holes, flicker, source color and edge color. The viewer follows while you drag. Hold `\`
  (or **Before**) for the engine's result. Each clip has its own adjustments, with undo (Ctrl+Z, Ctrl+Shift+Z),
  presets, and copy and paste (Ctrl+Shift+C, then right-click on clips in the queue).
  **Apply to clip** (Ctrl+Enter) writes `<clip>_alpha_refined` and `<clip>_cutout_refined` next to the engine's
  files, which never change. A clip keyed again gets its adjustments again by itself. Not in the Mac's MLX engine.
- **Frames to check**, on top of the fine adjust, lists the frames of a finished key that stand out from their
  neighbours: area, edge, holes, loose specks. It runs by itself after the key, on the processor, and can be
  stopped. The timeline marks them, the viewer circles the place. N and Shift+N go through them, X marks one as
  seen, V (held) alternates with the frames beside it. It is a suggestion: it looks at the engine's matte, not at
  the fine adjust, and misses what lasts three frames or more. Not in the Mac's MLX engine.
- Opened by a plugin, the window says which program sent the clip. **Key and send** keys it and sends the
  result back by itself when the run ends well, never after an error or a stop. **Send finished result**
  sends what is already there. A clip with adjustments is sent adjusted; what isn't applied yet is applied
  first. Closing the window cancels.

**Settings → Language** follows the system or fixes one of the nine languages (the app restarts to
switch). The plugins speak the same language.

### Nuke, Flame, After Effects, Premiere, Photoshop and Resolve

The `plugins/` folder holds one script or panel per program. Each sends the selected clip to
this app and brings the result back. Install them from **Settings → Plugins that open CorridorKey**; see
[plugins/README.md](plugins/README.md) for how to use each one. The ones for Nuke, Resolve,
After Effects and Premiere were opened in the real programs on Windows; Flame and Photoshop only ran against stand-ins. A TuNet model exported for Nuke was also rendered there.

The user manual ([Portuguese](manual/pt_BR.html), [English](manual/en.html)) explains the app and every plugin. It is
in the package, and opens from the help button (**?**) or F1; the guided tour is in the same menu.

### Other programs: the command line

`--cli` keys a clip, removes an object, or trains and uses a TuNet model without the window,
with one JSON message per line. See [docs/CLI.md](docs/CLI.md).

### The built-in plugin (effect)

**Settings → Built-in plugin (effect)** installs the CorridorKey effect for DaVinci Resolve and Nuke. It comes
inside the app (source in [effect/](effect/README.md)) and is always the version made for it. **Install** puts it in the
system folder both programs read and connects it to the engine; it asks once for your password (Windows: "allow
changes"). **Update** appears when the app has a newer one than the one installed.

### Report a bug

**Report a bug** (top right) saves your logs as a zip on the Desktop and opens a
pre-filled GitHub issue: describe the problem, drag the zip in, press Submit.

### Run from source (developers)

```sh
git clone https://github.com/opoeta/ck2-gui && cd ck2-gui
./ck2-gui            # Linux/macOS, needs uv
ck2-gui.bat          # Windows, needs uv
```

### Build and install on a Mac

```sh
bash packaging/build_mac.sh
```
Builds the app on an Apple Silicon Mac (macOS 14+), puts it in Applications and installs the
plugins of every Nuke, Flame, DaVinci Resolve, After Effects, Premiere and Photoshop it finds. It brings its
own Python and tools. `--plugins` repeats only the plugins, `--dmg` only makes the `.dmg`.

### Make a release (maintainer)

```sh
git tag v1.0.0 && git push origin v1.0.0
```
GitHub Actions (`.github/workflows/release.yml`) builds the `.exe`, AppImage and `.dmg`
and publishes them. "Run workflow" on the Actions tab builds them without a release.

## Picking what to keep (Mask and Remove screens)

The screens pick the same way, on any frame (the toolbar above the picture, or its key):

- **Point (P):** click on what to keep, right-click (or Ctrl/⌥-click) on what to remove.
- **Box (B):** drag a rectangle around an object or area. Use **+ Object** for more objects.
- **Lasso (L):** draw around an area to add it; **right-drag** or **Alt/⌥-drag** cuts an area
  away. With **Lasso: exact edge** ticked, the outline you drew is the edge; untick it to let
  SAM find the real edge of what's inside the lasso.
- **Magnetic (M):** a lasso that sticks to the strongest edge near the line. Right-drag or Alt/⌥-drag cuts.
- **Wand (W):** outlines the people, animals and objects of the frame (365 kinds); click one to add all of it,
  right-click to take it away. On anything else a click asks SAM. The first time it downloads D-FINE (80 MB).
- Ctrl+Z undoes, the wheel zooms, middle-drag pans, ←/→ step through frames.

The mask shows straight away. Then **Track through the whole clip**, scrub through it, fix any
frame where it drifts and track again. Your picks are saved with the clip.

## Mask screen: one selection, several destinations

Add the clip in **Key**, open **Mask** and click the viewer to load it. The first time, SAM 2.1 downloads
from Hugging Face (Large ≈ 0.9 GB). Pick what to keep and track it once (above), then tick in **Destination**
what you want made of it. The viewer follows the adjustments of the hint, the garbage matte and the final matte
live; nothing is written until you press the button at the bottom.

- **Hint for the Key screen:** a soft helper matte for CorridorKey, in `<clip>_roto/hint/` (PNG) in the clip's
  output folder. The clip in Key points at it. **Threshold** (Advanced) is how sure SAM has to be; the mask is cut
  there first, then shrunk or grown, then softened.
- **Garbage matte:** everything farther than the margin from what you picked (crew, stands, other actors) is
  painted with the clip's own screen colour, so it can't appear in any output. Written as `<clip>_roto/<clip>.mov`
  (ProRes 4444), which the clip in Key then uses as its input. Outputs still go to `out_<clip>/`.
- **Final matte:** real roto, also without a green screen, in the export folder (default `<clip>_roto_export/`
  in `out_<clip>/`) at the clip's full resolution. **Edges:** **MatAnyone 2** makes soft edges with hair detail
  and motion blur, **VideoMaMa** the finest hair (both need **Settings → Roto models**, and are free for
  non-commercial use only); **SAM only** gives solid edges and needs nothing more. The fine adjust of the Key screen
  works on it too.
  - `<clip>_alpha.######.exr`: the matte;
  - `<clip>_cutout.######.exr`: RGBA, **premultiplied**, in the clip's own colour values. The cutout of the Key
    screen is another kind: the engine writes straight alpha, and linear colours when it is EXR.
- **Shapes for Fusion:** `<clip>_shapes.setting`, one keyframed Polygon mask per object. Drag it into Fusion's node
  editor to fix the roto by hand. Shapes have solid edges, so the hair stays in the matte: a common setup is
  the matte for the hair and the shapes to clean up the body.

The hint and the garbage matte are made from frames 1280 pixels wide. The final matte needs the clip's **full
resolution**: if you tick it on a clip that was tracked for a hint, the screen says that it **has to be tracked
again** and does it with the same selection. Only SAM looks at a smaller copy (1024 lines; the model always works at
that size). At 4K MatAnyone 2 needs a lot of GPU memory: if it runs out, it tries again at 2160, 1440, then 1080
lines and says so in the log; **Resolution** (Advanced) sets it by hand.

**Projects of the Hint and Roto screens** (versions before this one) open where they are: `<clip>_roto` and
`<clip>_rotomatte`, also next to the clip. Nothing in them changes until you change something, and neither is deleted.
A clip that has both shows them under **Work**.

The screen runs in the official engine's Python environment, on the same GPU (NVIDIA or the Apple GPU); only the
soft edges and SAM 3 use the environment of the Roto models. It isn't available with the MLX engine. SAM is unloaded
automatically when keying starts, so CorridorKey gets the GPU memory.

### Settings → Roto models

The soft edges and SAM 3 (and the DaVinci Resolve plugin's **CorridorKey Roto** node) run in their own
environment next to the engine, `roto-env` (a few GB, with PyTorch for your GPU), because
SAM 3 needs a newer `transformers` than the engine can use. **Install** creates it.

- **MatAnyone 2** (optional, ticked by default) is made by S-Lab (NTU) under the
  **NTU S-Lab License 1.0: non-commercial use only**. The app shows the licence and only
  downloads it if you accept; **Remove MatAnyone 2** deletes it again.
- **SAM 3** is gated by Meta: press **Get access…**, request access with a free Hugging
  Face account, create a *Read* token and paste it in the token field. It's saved on this
  computer and, if the DaVinci Resolve plugin is installed, written to its `ofx.conf` too
  (bug reports remove it). SAM 2.1 doesn't need a token.

## GPU memory (Key screen)

- **Auto** picks the temporal window from free GPU memory; **Manual** lets you choose the
  window and **Low-VRAM mode**.
- **Use shared GPU memory** (on by default): when the GPU's own memory is full, keying keeps
  going in shared GPU memory (system RAM). Slower, but it doesn't stop. Turn it off to keep
  everything in the GPU's own memory: if a clip runs out of it, that clip is tried once more
  by itself with Low-VRAM mode and a smaller window.

## Hint files it detects automatically

| Next to the clip | Mode |
|---|---|
| `shot_AlphaHint.mp4` | full hint video |
| `shotFrameHint.png` / `.exr` | first-frame matte |
| `shot/Input/*.exr` + `shot/AlphaHint/` | frame sequence + hint sequence |

Dropping a folder of clips adds all of them.

## Remove screen: take an object out of the clip

1. Open **Remove**, pick the object and track it (above, but here the click marks what goes away).
2. **Correct the mask** with the brush (N) and the eraser (E): a shadow, for example. The painting is
   kept apart from the tracked mask, so tracking again doesn't erase it. A stroke can go on several
   frames and follow the object.
3. **Remove**, with one of three methods:
   - **Clean plate**, no AI and no GPU: every pixel comes from the frames where the object isn't in
     front of it (or from a frame or a picture that you choose). The camera has to stand still. The
     screen says when the camera moves, and how much of the background never appears.
   - **ProPainter** reuses the background of other frames, and **MiniMax-Remover** generates a new
     one, both from [Sammie-Roto 2](https://github.com/Zarxrax/Sammie-Roto-2). The first time, press
     **Install object removal…** (about 480 MB). 480p needs about 7 GB of GPU memory, 720p about 16 GB,
     1080p more than that. **Test this stretch** removes the object on 24 frames only and measures the time.
4. **Finish**: soften the seam, add grain. This is live, without the AI, and the saved file is what the
   viewer shows.
5. **Save clean clip** writes `out_<clip>/<clip>_clean.mov` (ProRes 4444, no sound), or a folder of EXR or 16-bit PNG
   frames, and adds it to the Key queue. A file that exists is never replaced: the next is `_clean_v2`.

With the AI, a **range** can be removed again without touching the other frames, and a run that was stopped
goes on where it was. What the AI paints is 8-bit: in an EXR clip, highlights above 1.0 are cut inside the
removed area. The clean plate keeps them.

## Train screen: teach it a look (TuNet)

[TuNet](https://github.com/tpc2233/tunet) learns the change between two versions of the same
frames, for example beauty work or a cleaned face, and then does it on the rest of the shot. Choose the
original and the finished frames (folders with matching names, or two videos), press **Train**
and stop when the preview looks right and the loss curve is flat. The model is saved when you stop, and
training goes on from there next time. **Advanced** has the learning rate, the loss (L1, or L1 + LPIPS for texture),
the tile overlap and the augmentations; they are written to `tunet.yaml` in the model's folder. Then apply it to a clip, or export it for Nuke or Flame.

Frames are read in 8 bits, so EXR and DPX aren't supported, and sound isn't copied.

## Files

- `ck2-gui`, `ck2-gui.bat` – run from source (`uv run --script`)
- `packaging/` – PyInstaller spec, Inno Setup script (Windows), AppImage builder (`build_linux.sh`, inside Rocky 8), icons
- `ck2/tools.py` – app folders, downloads uv/ffmpeg/engine (no package manager), `--task` mode
- `effect/` – the OpenFX effect for Resolve and Nuke: C++ source and installers. `packaging/build_effect.sh` builds it
  for Linux and macOS; `effect/prebuilt/` has the Windows one, compiled with Visual Studio
- `ck2/dcc_plugins.py`, `ck2/plugins_panel.py` – install that effect
- `ck2/bugreport.py` – Report a bug
- `ck2_gui.py` – entry point (PEP 723 header pulls in PySide6)
- `ck2/jobs.py` – clip and hint discovery, both engines' arguments, Mac size fitting and
  ffmpeg prep (no Qt)
- `ck2/plat.py` – OS differences: backend choice, notifications, app-menu / Applications launcher
- `ck2/apple_gpu.py` – runs the official engine on the Apple GPU (MPS) without modifying it
- `ck2/fine.py`, `ck2/refine.py` – the fine adjust: its controls, and the maths, which the engine's Python runs
  on the processor (one process for the viewer, one that writes the files); `tests/test_refine.py` needs that Python
- `ck2/keep_engine.py` – keeps the engine open between tests of a frame (`KeptEngine` in `ck2/procs.py`); `ck2/empty_hints.py`
  – also makes the engine begin at any frame, and key several ranges into one file with black between them; `tests/test_range.py`
- `ck2/screen_panel.py`, `ck2/screen_hint.py` – the hint from the screen's colour; `tests/test_screen_hint.py` needs the engine's Python
- `ck2/remove_tab.py`, `ck2/clean.py` – the Remove screen, and what puts the clean clip together (plate, painted
  masks, seam, grain) in the engine's Python; `tests/test_clean.py` needs it too
- `ck2/check.py` – the frames to check, measured by the engine's Python; `tests/test_check.py` needs it too
- `ck2/licenses.py`, `ck2/licenses/` – the models' licences: one table, the seal, and their texts
- `ck2/roto_tab.py` – picking and tracking, shared by the Mask screen (`ck2/mask_tab.py`) and the Remove screen;
  `ck2/roto_worker.py` – SAM, hint export, garbage matte, MatAnyone 2 edges, EXR and shape export
- `ck2/cv2_paths.py` – lets OpenCV read and write paths with accents on Windows, in the app's scripts and the engine
- `ck2/ck2_masks.py`, `ck2/setup_roto_env.py` – shared with ck2-davinci-plugin (keep them
  identical): lasso and SAM helpers, MatAnyone 2, Fusion shapes; the Roto environment installer
- `ck2/roto_models.py` – Settings → Roto models
- `ck2/remove_tab.py`, `ck2/removal.py` – the Remove screen and its download; `tests/test_remove.py`
- `ck2/train_tab.py`, `ck2/tunet_jobs.py`, `ck2/tunet/` – the Train screen; `tests/test_tunet.py`
- `ck2/extra_models.py` – MiniMax-Remover, VideoMaMa, repeated drawings, anime model
- `ck2/gpu.py`, `ck2/ck2_compat.py` – PyTorch for each card, and the fix the engine needs on 2.16
- `ck2/cli.py`, `docs/CLI.md` – the command line; `ck2/host_plugins.py`, `plugins/` – the plugins
- `ck2/i18n.py`, `ck2/lang/` – languages: English is the key; `tests/test_i18n.py` checks them
- `packaging/vendor.py` – fetches what goes inside the app; `… vendor.py pack nvidia` adds the
  Python packages for the full installer
- `ck2/setup_tab.py`, `ck2/key_tab.py`, `ck2/preview.py`, `ck2/procs.py`, `ck2/app.py`
- `ck2/ui.py`, `ck2/icons.py` – the look: colours, the shared widgets (one slider, sections, status line)
  and the icons; `tests/test_key_ui.py` checks the Key screen's logic without the engine
- `plugins/shared/ck2_texts.json` – the plugins' texts in the app's languages; `tests/test_host_plugins.py`
  checks that none is missing

`CK2_BACKEND=cuda|mps|mlx` forces a backend, which is useful for testing
the other UI.

## Licence

SAM 2.1 (code and checkpoints) and D-FINE (the wand's detector) are Apache 2.0. SAM 3 is Meta's, under the SAM Licence (gated
on Hugging Face). MatAnyone 2 is S-Lab's (NTU S-Lab License 1.0, non-commercial use only).
SAM 3 and MatAnyone 2 aren't included: they're downloaded when you install the Roto models,
and MatAnyone 2 only after you accept its licence. ProPainter (the Remove screen) is S-Lab's too
(S-Lab License 1.0, non-commercial use only) and is also downloaded only after you accept it,
as are MiniMax-Remover (CC BY-NC 4.0) and VideoMaMa (code CC BY-NC 4.0, weights Stability AI Community
License), both for non-commercial use only. TuNet is Apache 2.0 and included; `ck2/tunet/NOTICE` lists the
changes. The app shows a seal beside each model that has such terms, with the text of its licence.

The GUI code is yours. CorridorKey 2.0 (the model, and the official engine) is under the
Corridor Key Licence 2.0 (CC BY-NC-SA 4.0 with additional terms): it's free to use, including on
commercial shots, but an organisation with a revenue of over US$20 million a year needs a paid seat
for each person who uses it. Anything you build on it and release has to be free and keep the
CorridorKey name. The MLX port's
code is Apache 2.0, and its model files keep Corridor's licence.
