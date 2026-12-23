"""Interface language. The English text in the code is the key; ck2/lang/<code>.json holds the
translations ({"English text": "translation"}). A missing one shows in English. No Qt here.

    tr("Clip {n} of {total}", n=1, total=3)     translate now
    N_("ProPainter")                            only mark: a constant that is shown with tr(x) later
tests/test_i18n.py checks that every marked text exists in every language."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

LANGUAGES = {"en": "English", "pt_BR": "Português (Brasil)", "es": "Español", "fr": "Français",
             "de": "Deutsch", "it": "Italiano", "ja": "日本語", "zh_CN": "简体中文", "ko": "한국어"}
_table: dict[str, str] = {}
current = "en"


def match(locale: str) -> str:
    """"pt_PT" or "pt-BR" -> "pt_BR", "de_AT" -> "de", unknown -> "en"."""
    base = locale.replace("-", "_").split("_")[0].lower()
    return next((c for c in LANGUAGES if c.split("_")[0] == base), "en")


def pick(choice: str, system: str) -> str:
    """The saved choice: "auto" follows the system's locale, a language's code wins over it."""
    return match(system) if choice == "auto" else choice if choice in LANGUAGES else "en"


def load(code: str):
    global current
    current = code if code in LANGUAGES else "en"
    _table.clear()
    f = Path(__file__).with_name("lang") / f"{current}.json"
    if f.is_file():
        _table.update(json.loads(f.read_text(encoding="utf-8")))


def tr(text: str, **values) -> str:
    text = _table.get(text) or text
    return text.format(**values) if values else text


def N_(text: str) -> str:
    return text


@contextmanager
def english():
    """For text that leaves the app (the GitHub issue)."""
    saved = dict(_table)
    _table.clear()
    try:
        yield
    finally:
        _table.update(saved)
