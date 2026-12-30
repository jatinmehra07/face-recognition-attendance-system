# Face Recognition Attendance System

A computer-vision attendance system featuring **MobileNetV2 mask detection**, encrypted biometric records, and an interactive **Streamlit** analytics dashboard.

## Components

- **`train_mask_detector.py`:** Transfer-learning pipeline built with TensorFlow/Keras (`MobileNetV2`), OpenCV, and `scikit-learn` (224×224 RGB classification for `masked` / `unmasked` faces, exporting `models/mask_detector.h5`).
- **`main.ipynb` & `utils.py`:** Core recognition workflow, data handling, and attendance logging helpers.
- **`dashboard.py`:** Real-time Streamlit dashboard visualizing unique attendees, total check-ins, last check-in timestamp, recent attendance logs, check-ins per person, and hourly check-in frequency from `attendance/attendance_log.csv`.
- **`encrypted_data/`:** Storage folder for protected biometric artifacts.

## Tech Stack

- **Computer Vision & ML:** TensorFlow / Keras, MobileNetV2, OpenCV, scikit-learn, NumPy
- **Analytics & UI:** Streamlit, Pandas, Matplotlib

## Getting Started

### 1. Train the Mask Detector

Place training images under `dataset/fmd_training_data/<person_name>/` (with an optional `masked/` subfolder) and run:

```bash
python train_mask_detector.py
```

### 2. Launch the Attendance Dashboard

```bash
streamlit run dashboard.py
```
