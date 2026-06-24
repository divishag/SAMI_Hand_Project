from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

INPUT_DIR = Path(r"/Users/divishagupta/Library/CloudStorage/OneDrive-Personal/Divisha/DivishaStudies/Pes/Internships/CCBDCDSAML/Sami_hand_project/sample_images")
MASK_DIR = Path(r"/Users/divishagupta/Library/CloudStorage/OneDrive-Personal/Divisha/DivishaStudies/Pes/Internships/CCBDCDSAML/Sami_hand_project/outputs/masks")
OVERLAY_DIR = Path(r"/Users/divishagupta/Library/CloudStorage/OneDrive-Personal/Divisha/DivishaStudies/Pes/Internships/CCBDCDSAML/Sami_hand_project/outputs/overlays")
OUT_CSV = Path(r"/Users/divishagupta/Library/CloudStorage/OneDrive-Personal/Divisha/DivishaStudies/Pes/Internships/CCBDCDSAML/Sami_hand_project/outputs/csv/basic_sami_measurements.csv")

MASK_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

def largest_component(binary):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    if num_labels <= 1:
        return binary

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    component = np.zeros_like(binary)
    component[labels == largest_label] = 255
    return component

def make_hand_mask(gray):
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, th_normal = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    _, th_invert = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    h, w = gray.shape
    total = h * w

    candidates = []
    for th in [th_normal, th_invert]:
        fg_ratio = np.count_nonzero(th) / total
        score = abs(fg_ratio - 0.35)
        candidates.append((score, th))

    binary = min(candidates, key=lambda x: x[0])[1]

    kernel = np.ones((7, 7), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    binary = largest_component(binary)
    return binary

def measure_from_mask(mask):
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return None

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    hand_length = float(y_max - y_min)
    hand_width = float(x_max - x_min)

    # Wrist width approximation from lower hand region
    wrist_start = int(y_min + 0.82 * hand_length)
    wrist_end = int(y_min + 0.95 * hand_length)

    wrist_widths = []

    for y in range(wrist_start, wrist_end):
        row_x = np.where(mask[y, :] > 0)[0]
        if len(row_x) > 0:
            wrist_widths.append(row_x.max() - row_x.min())

    wrist_width = float(np.median(wrist_widths)) if wrist_widths else np.nan

    return {
        "hand_length_px": hand_length,
        "hand_width_px": hand_width,
        "wrist_width_px": wrist_width,
        "hand_width_to_length": hand_width / hand_length if hand_length > 0 else np.nan,
        "wrist_width_to_hand_length": wrist_width / hand_length if hand_length > 0 else np.nan,
        "bbox_x_min": int(x_min),
        "bbox_x_max": int(x_max),
        "bbox_y_min": int(y_min),
        "bbox_y_max": int(y_max)
    }

def draw_overlay(gray, mask, measurement):
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    x_min = measurement["bbox_x_min"]
    x_max = measurement["bbox_x_max"]
    y_min = measurement["bbox_y_min"]
    y_max = measurement["bbox_y_max"]

    cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

    hand_length = y_max - y_min
    wrist_y = int(y_min + 0.88 * hand_length)
    row_x = np.where(mask[wrist_y, :] > 0)[0]

    if len(row_x) > 0:
        cv2.line(
            overlay,
            (row_x.min(), wrist_y),
            (row_x.max(), wrist_y),
            (0, 0, 255),
            2
        )

    return overlay

rows = []
image_exts = [".jpg", ".jpeg", ".png"]

for img_path in tqdm(list(INPUT_DIR.glob("*"))):
    if img_path.suffix.lower() not in image_exts:
        continue

    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)

    if gray is None:
        print("Could not read:", img_path)
        continue

    mask = make_hand_mask(gray)
    measurement = measure_from_mask(mask)

    if measurement is None:
        print("No hand detected:", img_path)
        continue

    measurement["image"] = img_path.name
    rows.append(measurement)

    cv2.imwrite(str(MASK_DIR / f"{img_path.stem}_mask.png"), mask)

    overlay = draw_overlay(gray, mask, measurement)
    cv2.imwrite(str(OVERLAY_DIR / f"{img_path.stem}_overlay.png"), overlay)

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

print(df.head())
print("Saved CSV:", OUT_CSV)
print("Saved masks:", MASK_DIR)
print("Saved overlays:", OVERLAY_DIR)