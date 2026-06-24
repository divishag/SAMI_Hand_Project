from pathlib import Path
import pydicom

DICOM_DIR = Path(r"/Users/divishagupta/Library/CloudStorage/OneDrive-Personal/Divisha/DivishaStudies/Pes/Internships/CCBDCDSAML/Sami_hand_project/data/Digital Hand Atlas/DICOM")

files = [p for p in DICOM_DIR.rglob("*") if p.is_file()]

count = 0

for f in files:
    try:
        ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)

        print("\nFile:", f)
        print("Rows:", getattr(ds, "Rows", "missing"))
        print("Columns:", getattr(ds, "Columns", "missing"))
        print("PixelSpacing:", getattr(ds, "PixelSpacing", "missing"))
        print("ImagerPixelSpacing:", getattr(ds, "ImagerPixelSpacing", "missing"))
        print("PatientAge:", getattr(ds, "PatientAge", "missing"))
        print("PatientSex:", getattr(ds, "PatientSex", "missing"))

        count += 1
        if count >= 5:
            break

    except Exception:
        continue

print("\nDICOM files checked:", count)