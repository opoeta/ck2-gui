"""Every marked text is a literal and every language has it. No display, no Qt.

    python tests/test_i18n.py           check
    python tests/test_i18n.py --write   rewrite ck2/lang/en.json, the template for translators
"""
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

CK2 = Path(__file__).resolve().parents[1] / "ck2"
LANG = CK2 / "lang"
NAMES = re.compile(r"\{(\w*)[^{}]*\}")
TAGS = re.compile(r"<[^<>]+>")
# Calls whose string arguments are shown to a person.
SHOWN = {"setText", "setToolTip", "QLabel", "QPushButton", "QCheckBox", "QRadioButton", "QGroupBox", "addRow",
         "setPlaceholderText", "setWindowTitle", "setTitle", "addTab", "addItem", "setAccessibleName",
         "addButton", "information", "warning", "ask", "setFormat", "set_message"}


def name_of(call: ast.Call) -> str:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def literals(node):
    """String pieces written directly in an argument (not those inside tr() / N_())."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.JoinedStr):
        for part in node.values:
            yield from literals(part)
    elif isinstance(node, ast.BinOp):
        yield from literals(node.left)
        yield from literals(node.right)
    elif isinstance(node, ast.IfExp):
        yield from literals(node.body)
        yield from literals(node.orelse)


def scan():
    texts, bad, unwrapped = {}, [], []
    for path in sorted(CK2.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            fn, where = name_of(node), f"{path.name}:{node.lineno}"
            if fn in ("tr", "N_") and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    texts.setdefault(arg.value, where)
                    given = {k.arg for k in node.keywords}
                    if fn == "tr" and None not in given and given != set(NAMES.findall(arg.value)) and given:
                        bad.append(f"{where}: placeholders and arguments differ")
                    if fn == "tr" and not given and NAMES.search(arg.value):
                        bad.append(f"{where}: placeholders without arguments")
                elif fn == "N_" or not isinstance(arg, (ast.Name, ast.Attribute, ast.Subscript)):
                    bad.append(f"{where}: {fn}() needs a string literal")
            elif fn in SHOWN:
                for arg in node.args:
                    for s in literals(arg):
                        # HTML tags and styles aren't words
                        if re.search(r"[^\W\d_]{2,} +[^\W\d_]{2,}", TAGS.sub("", s)) and "color:" not in s:
                            unwrapped.append(f"{where}: {s!r}")
    return texts, bad, unwrapped


def check(table: dict, texts, name: str) -> list[str]:
    bad = [f"{name}: missing {t!r}" for t in texts if not table.get(t)]
    bad += [f"{name}: unknown {t!r}" for t in table if t not in texts]
    for t, v in table.items():
        if t in texts and v:
            if Counter(NAMES.findall(t)) != Counter(NAMES.findall(v)):
                bad.append(f"{name}: other placeholders in {t!r}")
            if Counter(TAGS.findall(t)) != Counter(TAGS.findall(v)):
                bad.append(f"{name}: other HTML tags in {t!r}")
    return bad


if __name__ == "__main__":
    texts, bad, unwrapped = scan()
    if "--write" in sys.argv:
        LANG.mkdir(exist_ok=True)
        (LANG / "en.json").write_text(json.dumps({t: t for t in texts}, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8", newline="\r\n")
    files = sorted(LANG.glob("*.json"))
    assert files, "ck2/lang/en.json is missing: run with --write"
    for f in files:
        bad += check(json.loads(f.read_text(encoding="utf-8")), texts, f.name)
    assert not bad, "\n".join(bad)
    assert not unwrapped, "text not wrapped in tr():\n" + "\n".join(unwrapped)
    # the checks themselves
    assert check({"a {n} <b>x</b>": "{m} x"}, {"a {n} <b>x</b>"}, "t") == [
        "t: other placeholders in 'a {n} <b>x</b>'", "t: other HTML tags in 'a {n} <b>x</b>'"]
    print("ok", len(texts), "texts")
