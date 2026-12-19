"""Rebuild solution/data/ocr_outputs.json from the saved outputs of 01_ocr_vlm.ipynb.

Needed when the notebook runs on a remote Colab runtime from VS Code: the JSON file is written on
the remote machine, but the last cell also prints it between markers, and those outputs are saved
inside the .ipynb when the notebook is saved locally.

  python solution/notebooks/extract_ocr_outputs.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE / "01_ocr_vlm.ipynb"
DEST = HERE.parent / "data" / "ocr_outputs.json"
BEGIN, END = "=====OCR_OUTPUTS_JSON_BEGIN=====", "=====OCR_OUTPUTS_JSON_END====="


def main():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    text = ""
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            text += "".join(out.get("text", [])) if isinstance(out.get("text"), list) else out.get("text", "")
    if BEGIN not in text or END not in text:
        sys.exit("No OCR JSON found in the notebook outputs: run the last cell, SAVE the notebook (Ctrl+S), retry.")
    payload = json.loads(text.split(BEGIN, 1)[1].split(END, 1)[0].strip())
    DEST.parent.mkdir(exist_ok=True)
    DEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for sid, entry in payload.items():
        print(f"{sid}: engine={entry.get('selected')} metrics={json.dumps(entry.get('metrics'), ensure_ascii=False)[:200]}")
    print(f"written {DEST}")


if __name__ == "__main__":
    main()
