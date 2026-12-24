"""TuNet's own logic: the config, the log parser and the pair checks (no GPU, no PyTorch).
Run with any Python that has Pillow: python tests/test_tunet.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image  # noqa: E402

from ck2 import tunet_jobs as t  # noqa: E402
from ck2.tunet.prepare import check_pairs, slices  # noqa: E402

line = ("20:54:21 [INFO] Epoch[2] Step[505] (5/500), L1:0.1924(Avg:0.2292), LR:1.0e-04, "
        "T/Step:0.090s (D:0.000 T:0.001 C:0.068)")
assert t.parse_log(line) == {"epoch": 2, "step": 505, "done": 5, "total": 500, "loss": 0.1924,
                             "average": 0.2292}
assert t.parse_log("frame 3/20") == {"done": 3, "total": 20}
assert t.parse_log("20:54:24 [INFO] Saved preview (3 samples) (E1, S35, #0)") is None

assert (slices(512, 512), slices(513, 512), slices(1920, 512), slices(1080, 512)) == (1, 2, 5, 3)


def pictures(folder: Path, *names, size=(600, 520)):
    folder.mkdir(exist_ok=True)
    for n in names:
        Image.new("RGB", size).save(folder / n)
    return folder


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    a, b = pictures(td / "a [v2]", "1.png", "2.png"), pictures(td / "b", "1.png", "2.png")
    assert check_pairs(a, b, 512, 2) is None
    assert "batch size" in check_pairs(a, b, 512, 99)
    assert "smaller than the training size 1024" in check_pairs(a, b, 1024)
    assert "3.png" in check_pairs(a, pictures(td / "c", "1.png", "2.png", "3.png"), 512)
    assert "file names" in check_pairs(a, pictures(td / "d", "1.jpg", "2.jpg"), 512)
    assert "the finished one" in check_pairs(a, pictures(td / "e", "1.png", "2.png", size=(700, 520)), 512)
    (td / "f").mkdir()
    assert "No images" in check_pairs(a, td / "f", 512)
    (td / "f/1.png").write_bytes(b"not a picture")
    (td / "f/2.png").write_bytes(b"not a picture")
    assert "Can't read 1.png" in check_pairs(a, td / "f", 512)

    model = td / "model é"
    video = td / "clip.mov"
    video.touch()
    model.mkdir()
    t.stop_training(model)
    cfg = t.write_config(model, a, video, resolution=1024, size=128, batch_size=3, amp=False, affine=True)
    c = json.loads(cfg.read_text(encoding="utf-8"))
    assert c == t.read_config(model)
    assert c["data"] == {"src_dir": str(a.resolve()), "dst_dir": str(model.resolve() / "frames_finished"),
                         "output_dir": str(model.resolve()), "resolution": 1024, "overlap_factor": .25}
    assert c["model"]["model_size_dims"] == 128 and c["training"] == {
        "batch_size": 3, "use_amp": False, "lr": 1e-4, "loss": "l1", "lambda_lpips": 1.0, "iterations_per_epoch": 500}
    assert [x["_target_"] for x in c["dataloader"]["datasets"]["shared_augs"]] == ["albumentations.Affine"]
    assert not (model / t.STOP).exists(), "a Stop from the last run must not end the next one"
    assert t.read_config(td / "nowhere") == {}

    argv, env = t.train_cmd(td, model)
    assert argv[1].endswith("train.py") and argv[-1] == str(cfg) and env["PYTHONPATH"] == str(t.libs_dir(td))
    assert t.default_output(video).parent == video.parent / "out_clip"
    assert t.default_output(video).name == "clip_tunet.mov" and t.default_output(a).name == "a [v2]_tunet"
    assert not t.installed(td)
    (td / "removal").mkdir()
    t.mark_installed(td)
    assert t.installed(td)

sys.path.insert(0, str(Path(t.__file__).parent / "tunet" / "utils"))
import convert_nuke  # noqa: E402
import torch  # noqa: E402
from torch.jit._script import script  # noqa: E402

x = torch.rand(1, 3, 5, 7)
up = convert_nuke.Double()
assert torch.equal(up(x), torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True))
assert "interpolate" not in script(convert_nuke.UNet(hidden_size=4)).up1.up.code, "Nuke 17 can't load F.interpolate"

print("ok")
