"""Build assets/dictionary.json from assets/dictionary_source.csv.

Edit the CSV (Excel, Google Sheets or PyCharm), never the JSON.
Run from the project folder:   python tools/build_dictionary.py

To add a language: add a column to the CSV (and a '<code>_roman' column if you want
a transliteration) and add one line to LANGUAGES below. No other code changes.
"""
import csv
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "dictionary_source.csv"
OUT = ROOT / "assets" / "dictionary.json"
CLASSES_FILE = ROOT / "ml" / "data" / "classes.txt"

# code: (English name, native name, TTS locale, has transliteration column, review status)
# Change the status to "reviewed" once a speaker of the language has checked every word.
# The order here is the order of the language menu in the app.
LANGUAGES = {
    "en": ("English", "English", "en-US", False, "reviewed"),
    "fr": ("French", "Français", "fr-FR", False, "draft"),
    "de": ("German", "Deutsch", "de-DE", False, "draft"),
    "ru": ("Russian", "Русский", "ru-RU", True, "draft"),
    "es": ("Spanish", "Español", "es-ES", False, "draft"),
    "el": ("Greek", "Ελληνικά", "el-GR", True, "draft"),
}


def read_rows():
    text = SOURCE.read_text(encoding="utf-8-sig")        # Excel may add a BOM
    lines = text.splitlines()
    delimiter = ";" if lines[0].count(";") > lines[0].count(",") else ","   # Czech Excel uses ;
    return list(csv.DictReader(lines, delimiter=delimiter))


def main():
    if not SOURCE.exists():
        sys.exit(f"{SOURCE} not found")
    problems, words = [], {}
    for row in read_rows():
        cls = (row.get("class") or "").strip().lower()
        if not cls:
            continue
        entry = {}
        for code, (_, _, _, has_roman, _) in LANGUAGES.items():
            text = (row.get(code) or "").strip()
            if not text:
                problems.append(f"{cls}: missing '{code}'")
                continue
            entry[code] = {"text": text}
            if has_roman:
                roman = (row.get(f"{code}_roman") or "").strip()
                if roman:
                    entry[code]["roman"] = roman
                else:
                    problems.append(f"{cls}: missing '{code}_roman'")
        words[cls] = entry

    if CLASSES_FILE.exists():                           # compare with the trained classes
        classes = [l.strip() for l in CLASSES_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        problems += [f"{c}: trained class has no row in the CSV" for c in classes if c not in words]
        for w in words:
            if w not in classes:
                print(f"note: '{w}' is in the CSV but not in ml/data/classes.txt")

    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  -", p)
        sys.exit(1)

    languages = {
        code: {"name": n, "native": native, "tts": tts, "romanization": roman, "status": status}
        for code, (n, native, tts, roman, status) in LANGUAGES.items()
    }
    data = {"version": datetime.date.today().isoformat(), "languages": languages,
            "words": dict(sorted(words.items()))}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK: {len(words)} words x {len(languages)} languages -> {OUT}")


if __name__ == "__main__":
    main()
