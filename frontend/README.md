# Hand Results Viewer

Small Streamlit app for browsing the generated hand-processing outputs.

## Run

```bash
cd frontend
streamlit run app.py
```

The app reads from:

- `outputs/overlays`
- `outputs/masks`
- `outputs/hand_landmarks`
- `models/YOLO_Universal_Anatomical_Landmark_Detection/universal_landmark_detection/hand_ratios.csv`
