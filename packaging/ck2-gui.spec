# PyInstaller spec for ck2-gui: builds dist/ck2-gui/ (Linux, Windows) or
# dist/CorridorKey 2.0.app (macOS), with two programs inside:
#   ck2-gui   the app (no console window on Windows/macOS)
#   ck2-task  the same code with a console, for background setup steps
# Run from the repo root:  pyinstaller packaging/ck2-gui.spec
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"
ICON = str(ROOT / "packaging" / ("ck2-gui.ico" if IS_WIN else "ck2-gui.icns" if IS_MAC else "ck2-gui.png"))

datas = [
    (str(ROOT / "ck2" / "apple_gpu.py"), "ck2"),     # run by the engine's own Python
    (str(ROOT / "ck2" / "ck2_compat.py"), "ck2"),    # copied into the engine's environment
    (str(ROOT / "ck2" / "roto_worker.py"), "ck2"),
    (str(ROOT / "ck2" / "cv2_paths.py"), "ck2"),  # imported by refine.py, and copied into the engine's start-up hook
    (str(ROOT / "ck2" / "empty_hints.py"), "ck2"),  # copied into that hook too
    (str(ROOT / "ck2" / "keep_engine.py"), "ck2"),  # and this one
    (str(ROOT / "ck2" / "screen_hint.py"), "ck2"),
    (str(ROOT / "ck2" / "refine.py"), "ck2"),  # run by the engine's own Python
    (str(ROOT / "ck2" / "still.py"), "ck2"),  # run by the engine's own Python
    (str(ROOT / "ck2" / "clean.py"), "ck2"),
    (str(ROOT / "ck2" / "check.py"), "ck2"),  # run by the engine's own Python
    (str(ROOT / "ck2" / "licenses"), "ck2/licenses"),    # texts of the models' licences
    (str(ROOT / "ck2" / "extra_models.py"), "ck2"),
    (str(ROOT / "ck2" / "things.py"), "ck2"),
    (str(ROOT / "ck2" / "tunet"), "ck2/tunet"),          # TuNet: run by the engine's own Python
    (str(ROOT / "ck2" / "lang"), "ck2/lang"),
    (str(ROOT / "manual"), "manual"),                    # opened by Help / F1
    (str(ROOT / "ck2" / "ck2_masks.py"), "ck2"),         # imported by roto_worker.py (engine / roto-env Python)
    (str(ROOT / "ck2" / "setup_roto_env.py"), "ck2"),    # Setup -> Roto models
    (str(ROOT / "plugins"), "plugins"),                  # Nuke, Flame, Adobe, Resolve: ck2/host_plugins.py
    (str(ROOT / "ck2-gui.svg"), "."),
]
# The effect for Resolve and Nuke, installed by ck2/plugins_panel.py: packaging/build_effect.sh makes the zip.
effect = ROOT / "effect"
ready = effect / "prebuilt" / f"CorridorKey2-ofx-{'windows' if IS_WIN else 'macos' if IS_MAC else 'linux'}.zip"
if ready.is_file():
    datas += [(str(ready), "effect/prebuilt"), (str(effect / "support"), "effect/support"),
              (str(effect / "fusion"), "effect/fusion"), (str(effect / "LICENSE"), "effect"),
              (str(effect / ("install.ps1" if IS_WIN else "install.sh")), "effect")]
else:
    print(f"WARNING: {ready} is missing: this app goes without the effect for Resolve and Nuke")
if (ROOT / "packaging" / "vendor").is_dir():         # uv, ffmpeg, Python 3.12: packaging/vendor.py
    datas.append((str(ROOT / "packaging" / "vendor"), "vendor"))
hidden = ["ck2.dcc_plugins", "ck2.bugreport", "ck2.plugins_panel", "ck2.host_plugins", "certifi"]
excludes = ["tkinter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
            "PySide6.QtQuick3D", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtMultimedia",
            "PySide6.QtPdf", "PySide6.QtBluetooth", "PySide6.QtPositioning", "PySide6.QtSensors",
            "numpy", "cv2"]  # refine.py and clean.py use them in the engine's Python, never in the window's

a = Analysis([str(ROOT / "ck2_gui.py")], pathex=[str(ROOT)], datas=datas, hiddenimports=hidden,
             excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)

gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ck2-gui", console=False,
          icon=ICON, upx=False)
task = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ck2-task", console=True,
           icon=ICON, upx=False)
coll = COLLECT(gui, task, a.binaries, a.datas, name="ck2-gui", upx=False)

if IS_MAC:
    app = BUNDLE(coll, name="CorridorKey 2.0.app", icon=ICON, bundle_identifier="io.github.roosaramendis.ck2-gui",
                 info_plist={"NSHighResolutionCapable": True, "LSMinimumSystemVersion": "14.0",
                             "CFBundleShortVersionString": open(ROOT / "ck2" / "__init__.py").read()
                             .split('__version__ = "')[1].split('"')[0]})
