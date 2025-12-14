# check_exdark_labels.py
from pathlib import Path

root = Path("data/ExDark_yolo/labels")

for split in ["train", "val", "test"]:
    d = root / split
    files = list(d.glob("*.txt"))
    empty = [f for f in files if f.stat().st_size == 0]
    print(
        f"{split}: total={len(files)}, "
        f"empty={len(empty)}, "
        f"ratio={len(empty) / len(files):.3f}"
    )
