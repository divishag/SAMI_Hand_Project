from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"
OVERLAYS_DIR = OUTPUTS_DIR / "overlays"
MASKS_DIR = OUTPUTS_DIR / "masks"
LANDMARKS_DIR = OUTPUTS_DIR / "hand_landmarks"
RATIOS_CSV = (
    ROOT
    / "models"
    / "YOLO_Universal_Anatomical_Landmark_Detection"
    / "universal_landmark_detection"
    / "hand_ratios.csv"
)


st.set_page_config(page_title="Hand Results Viewer", layout="wide")


@st.cache_data
def load_ratio_table() -> pd.DataFrame:
    df = pd.read_csv(RATIOS_CSV)
    df["image_key"] = df["image"].str.replace(".jpg", "", regex=False)
    return df


def output_image_path(folder: Path, image_key: str, suffix: str) -> Path:
    return folder / f"{image_key}{suffix}"


def find_ratio_row(df: pd.DataFrame, image_key: str) -> pd.DataFrame:
    row = df[df["image_key"] == image_key].copy()
    if row.empty:
        return row
    columns = [c for c in df.columns if c != "image_key"]
    return row[columns]


def show_gallery(title: str, folder: Path, suffix: str, df: pd.DataFrame, file_limit: int) -> None:
    st.subheader(title)
    rows = df.head(file_limit)
    if rows.empty:
        st.info(f"No rows found in {RATIOS_CSV}")
        return

    cols = st.columns(2)
    for index, row in enumerate(rows.itertuples(index=False)):
        image_path = output_image_path(folder, row.image_key, suffix)
        if not image_path.exists():
            continue
        with cols[index % 2]:
            st.image(str(image_path), caption=row.image, width="stretch")


def show_landmark_results(df: pd.DataFrame, file_limit: int) -> None:
    st.subheader("Landmark results and ratios")
    rows = df.head(file_limit)
    if rows.empty:
        st.info(f"No rows found in {RATIOS_CSV}")
        return

    for row in rows.itertuples(index=False):
        image_path = output_image_path(LANDMARKS_DIR, row.image_key, "_pred.png")
        if not image_path.exists():
            continue

        st.markdown(f"#### {row.image}")
        st.image(str(image_path), width="stretch")

        ratio_row = find_ratio_row(df, row.image_key)
        if ratio_row.empty:
            st.warning(f"No ratio row found for {row.image}")
            continue

        pretty_row = ratio_row.T.reset_index()
        pretty_row.columns = ["metric", "value"]
        st.dataframe(pretty_row, width="stretch", hide_index=True)
        st.divider()


def main() -> None:
    st.title("After landmark detection")
    st.write(
        "A quick view of the generated overlays, masks, and landmark predictions, with the ratio summary shown under each landmark image."
    )

    ratio_df = load_ratio_table()

    with st.sidebar:
        st.header("Display settings")
        overlay_limit = st.slider("Overlay images", 1, 6, 4)
        mask_limit = st.slider("Mask images", 1, 6, 4)
        landmark_limit = st.slider("Landmark images", 1, 8, 6)
        st.caption("The CSV image column is the source of truth, e.g. `3205.jpg` -> `3205_pred.png`.")

    st.header("Overlays")
    show_gallery("Overlay images", OVERLAYS_DIR, "_overlay.png", ratio_df, overlay_limit)

    st.header("Masks")
    show_gallery("Mask images", MASKS_DIR, "_mask.png", ratio_df, mask_limit)

    st.header("Landmarks")
    show_landmark_results(ratio_df, landmark_limit)


if __name__ == "__main__":
    main()