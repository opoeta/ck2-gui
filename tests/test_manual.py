"""The manual: both languages have the same sections, and every link and picture exists."""
import re
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "manual"
ids = {}
for lang in ("pt_BR", "en"):
    t = (D / f"{lang}.html").read_text(encoding="utf-8")
    ids[lang] = re.findall(r' id="([^"]+)"', t)
    assert len(set(ids[lang])) == len(ids[lang]), "repeated id"
    for ref in re.findall(r'(?:href|src)="([^"]+)"', t):
        assert ref[1:] in ids[lang] if ref[0] == "#" else (D / ref).is_file(), f"{lang}: {ref}"
    assert f"img/{'en' if lang == 'pt_BR' else 'pt_BR'}/" not in t, "picture of the other language"
assert ids["en"] == ids["pt_BR"], "sections differ"
print("ok")
