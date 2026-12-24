# CorridorKey inside other programs

Small plugins that start the CorridorKey app's command line and bring the result back. They contain no AI
code: the app must be installed, and **opened once**, so that it writes `~/.ck2-gui/cli.json`, which is how
the plugins find it. Results go to a new folder every time (`CorridorKey/<clip>_001`, `_002`, ...).

`ck2/host_plugins.py` installs and removes them without administrator rights (exception: Flame before 2026).
It makes a backup (`*.ck2-backup`) of any file of yours that it has to change or replace.

| Host | Tested? |
|---|---|
| Nuke 13+ | Yes, on Nuke 17.1v2 for Windows in terminal mode: real key and removal of 8 frames, cancel, result nodes, mask and anamorphic formats. **Not tested:** the menu, the panel and the progress window (they need the Nuke window), other versions, macOS, Linux |
| After Effects | The panel was opened in After Effects on Windows. A whole key from it is **not yet confirmed**; it ran against a stand-in |
| Premiere Pro 25.6+ | The panel was opened in Premiere 26.5 on Windows. A whole key from it is **not yet confirmed**; it ran against a stand-in written from Adobe's documentation |
| DaVinci Resolve | On Resolve Studio 21.2 for Windows it opens from the menu and finds the clip. A whole key **not yet confirmed**; ran against a stand-in |
| Flame 2023.1+ | **Not in Flame.** Ran against a stand-in |
| Photoshop | **Not in Photoshop.** The script ran against a stand-in, and made a real cutout with the app on Windows |

Without the window: `ck2-task --cli plugins` installs the plugins of every program found, and
`--cli plugins --export <folder>` writes `CorridorKey.jsx` (After Effects) and `CorridorKey.ccx` (Premiere).

`python tests/test_host_plugins.py` checks installing, removing and the communication with the app.

The plugins speak the app's language (Settings → Language): their texts are in `shared/ck2_texts.json`, and a
text without a translation stays in English. The names below are the English ones. In the app's window,
**Key and send** keys the clip and sends the result back by itself when the run ends well, never after an
error or a stop; **Send the finished result** sends a result that is already there.

## Nuke

- **Key selected Read…** (menu CorridorKey): select one Read, or any node after it. It opens in the CorridorKey
  app; press **Key and send** there (the result comes back by itself when the key ends well). You get two Reads
  (foreground, matte) joined with Copy and Premult.
- **Remove with a mask…**: select the plate and the mask (a Read and a Roto, for example). White = erase.
- Both ask for the **Frames** as first-last (1001-1240) and the **Output folder**.
- The frames are first exported with Nuke's own progress bar (Nuke waits for that part), then the app works in
  the background and you can go on. EXR, in the script's working space, so colours match the plate.
- Installing adds one marked block to `~/.nuke/init.py`; removing takes exactly that block out.

## After Effects

- Turn on *Preferences > Scripting & Expressions > Allow Scripts to Write Files and Access Network*.
- *Window > CorridorKey App.jsx*, select a footage layer, **Key selected layer**. It opens in the
  CorridorKey app; press **Key and send** there (the result comes back by itself when the key ends well). The cutout (ProRes 4444 with alpha) appears above it with the same trim, transform and effects; the original layer is hidden.
- Video files and EXR / PNG / JPG sequences (alone in their folder). Only the footage itself is keyed, not
  the effects on the layer.
- After an update of After Effects with a new settings folder (25.4 -> 25.5) install the plugin again.

## Premiere Pro

A UXP panel, because Adobe is retiring CEP and an unsigned CEP panel needs a registry / defaults switch
(`PlayerDebugMode`). We don't use CEP and never touch that switch. UXP needs no signature, but three things from you:

1. In Premiere: *Settings > Plugins > Enable developer mode*. Adobe's installation page asks for it.
2. Double-click `~/.ck2-gui/premiere/CorridorKey.ccx` and choose Install. Creative Cloud warns that it doesn't
   come from the Marketplace.
3. UXP can't start a program with arguments, only open a file. So the panel opens a small script, and
   Premiere asks for your permission the first time. A command window (Terminal on macOS) stays open during the key.

*Window > UXP Plugins > CorridorKey App*, select one clip in the timeline, **Key selected clip**. It opens in the
CorridorKey app; press **Key and send** there (the result comes back by itself when the key ends well). The cutout goes on
the first free track above, and the original clip is disabled. Video files at normal speed only.

## DaVinci Resolve

- Needs Python 3 on the computer. On the Edit page: *Workspace > Scripts > CorridorKey App*.
- Opens the selected clip (older versions: the one under the playhead) in the CorridorKey app; press
  **Key and send** there. Closing the window cancels. The plugin puts the cutout on the first free track
  above and disables the original. Normal speed and the timeline's frame rate only.
- Camera RAW (R3D, BRAW, ARRIRAW, DNG) and frame sequences: Resolve first renders the used part in a temporary
  timeline, without grade or sizing, at most 4096 wide. The timeline and that movie are deleted afterwards.
  Your Deliver settings are saved before and put back.
- This is separate from the OpenFX plugin in the app's plugin list.

## Flame

- Media Panel, right-click a clip, *CorridorKey > Key*. The clip is exported as EXR with Flame's own preset
  (Flame waits for that part) and opens in the CorridorKey app. Press **Key and send** there: foreground
  and matte are imported next to the clip.
- The clip must be scene-linear or video (Rec.709, sRGB). A log clip is refused: convert it to scene-linear first.
- The visible length is exported: the results have no handles and no timecode.
- The results are scene-linear EXR. If the clip was video (Rec.709), check the colour space of the imported clips.
- Before Flame 2026 the plugin goes into `/opt/Autodesk/shared/python`. If that folder is protected, the
  installer shows the `sudo` command to run.

## Photoshop

- *File > Scripts > Browse…*, `CorridorKey.jsx` in `~/.ck2-gui/photoshop` (on macOS press Cmd+Shift+G in the file
  window and type that folder). To have it in the menu, copy the file to `Presets/Scripts` in Photoshop's own folder
  (this may need an administrator) and restart Photoshop.
- Choose the selected layer or the whole picture, and a new layer or a mask on a copy. A selection can be the
  hint, but only a precise one: the engine follows it closely, and a rectangle comes back as a rectangle. It opens in the CorridorKey app; press **Key and send** there. The original is only hidden.
- 8, 16 and 32 bits; RGB, CMYK, Lab and grayscale. In 32 bits the result is a mask, so that no brightness is lost.
- Tested from 640 x 360 to 6000 x 4000 pixels. A picture of 301 x 169 came back wrong: enlarge small ones first.
- Photoshop waits meanwhile; its progress bar has Cancel. A command window (Terminal on macOS) stays open during the key.

## Known limits

- The app can't start in the middle of a clip: a trimmed clip is keyed from the first frame of its file.
- R3D and BRAW from After Effects and Premiere: DaVinci Resolve Studio must be open, the app reads them through it.
- Object removal is only in the Nuke plugin.
