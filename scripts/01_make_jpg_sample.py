from pathlib import Path
import shutil

JPG_DIR = Path(r"/Users/divishagupta/Library/CloudStorage/OneDrive-Personal/Divisha/DivishaStudies/Pes/Internships/CCBDCDSAML/Sami_hand_project/data/Digital Hand Atlas/JPGimages")
SAMPLE_DIR = Path(r"/Users/divishagupta/Library/CloudStorage/OneDrive-Personal/Divisha/DivishaStudies/Pes/Internships/CCBDCDSAML/Sami_hand_project/sample_images")

SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

image_exts = [".jpg", ".jpeg", ".png"]
images = [p for p in JPG_DIR.rglob("*") if p.suffix.lower() in image_exts]

print("Total JPG images found:", len(images))

for img in images[:20]:
    shutil.copy2(img, SAMPLE_DIR / img.name)

print("Copied 20 images to:", SAMPLE_DIR)