"""Add-on update: a "Compare before vs after" button in the Gradio app's Admin tab.

Run once from Colab, after apply_improvements.py:
    %run /content/drive/MyDrive/retail-agentic-ai/apply_compare_button.py

Changes one file, src/ui/app.py (backed up to data/processed/patch_backup/compare_button_<time>/).
Running it again reports "already done". If app.py was edited since, nothing is changed.
"""
import base64, gzip, hashlib, shutil, sys
from datetime import datetime
from pathlib import Path

OLD, NEW = "df111caaab5c33e140402a3d3dcc673449a6e8f2ca965b30889576fbea706879", "5d4c5e472f64151f0a246bdc48d39a28b69839c5be4b1486210a34036c80a345"
CONTENT = gzip.decompress(base64.b64decode("".join("""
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
gnPDLbOM+kIL73Cu/vN6Lo15/T9yvX+JfS0AAA==
""".split())))


def _root():
    here = Path(globals()["__file__"]).resolve().parent if globals().get("__file__") else None
    for c in [here, Path.cwd(), Path("/content/drive/MyDrive/retail-agentic-ai")]:
        if c and (c / "src" / "ui" / "app.py").exists():
            return c
    raise SystemExit("Project folder not found - run this file from the project root.")


ROOT = _root()
app = ROOT / "src" / "ui" / "app.py"
current = hashlib.sha256(app.read_bytes()).hexdigest()
if "def compare_evaluation" not in (ROOT / "src" / "showcase.py").read_text(encoding="utf-8"):
    print("Run apply_improvements.py first - the button needs showcase.compare_evaluation().")
elif current == NEW:
    print("already done  src/ui/app.py")
elif current != OLD and "--force" not in sys.argv:
    print("Nothing changed: src/ui/app.py differs from the expected version.")
    print("Re-run with %run apply_compare_button.py --force to overwrite it (a backup is kept).")
else:
    backup = ROOT / "data" / "processed" / "patch_backup" / f"compare_button_{datetime.now():%Y%m%d_%H%M%S}"
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(app, backup / "app.py")
    app.write_bytes(CONTENT)
    print("updated  src/ui/app.py  (Admin tab: Compare before vs after)")
    print(f"Backup: {backup}")
    print("Next: Runtime > Restart session, run the setup cell, then launch the app again.")
