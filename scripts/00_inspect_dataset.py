from pathlib import Path
import pandas as pd
from PIL import Image
from tqdm import tqdm

DATA_DIR = Path(r"C:\sami_hand_project\data\digital_hand_atlas")
OUT_CSV = Path(r"C:\sami_hand_project\outputs\csv\dataset_inventory.csv")

image_exts = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

rows = []

for p in tqdm(list(DATA_DIR.rglob("*"))):
    if p.suffix.lower() in image_exts:
        try:
            with Image.open(p) as img:
                w, h = img.size
                mode = img.mode
        except Exception:
            w, h, mode = None, None, "ERROR"

        rows.append({
            "path": str(p),
            "filename": p.name,
            "extension": p.suffix.lower(),
            "width": w,
            "height": h,
            "mode": mode
        })

df = pd.DataFrame(rows)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV, index=False)

print("Total images found:", len(df))
print(df.head())
print("Saved:", OUT_CSV)