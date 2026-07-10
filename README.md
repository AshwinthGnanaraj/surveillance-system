# Surveillance Detection using CCTV Cameras

A Python-based surveillance system that detects people, motion, and unusual activity from CCTV camera feeds (RTSP streams, webcams, or recorded video files) in real time, with optional YOLOv8 object detection and alerting.

## ✨ Features

- **Person detection** using OpenCV's built-in HOG descriptor (no extra downloads required)
- **Optional YOLOv8 object detection** for higher accuracy (people, vehicles, bags, etc.)
- **Motion / anomaly detection** using background subtraction (MOG2)
- **Multi-source input**: webcam, local video file, or RTSP CCTV stream URL
- **Event logging** — every detection is timestamped and written to `data/logs/events.csv`
- **Snapshot capture** — saves a frame whenever a person/anomaly is detected
- **Configurable** via `config.yaml` (thresholds, source, model choice, ROI, etc.)
- **On-screen alerts** with bounding boxes and live FPS counter

## 📁 Project Structure

```
surveillance-detection-cctv/
├── src/
│   ├── main.py              # Entry point — runs the detection pipeline
│   ├── detector.py          # Person/object detection (HOG or YOLOv8)
│   ├── motion_detector.py   # Background-subtraction motion/anomaly detection
│   ├── alert.py             # Logging + snapshot alerting
│   └── utils.py             # Helper functions (config loading, drawing, etc.)
├── data/
│   ├── sample_videos/       # Put test video files here
│   └── logs/                # Auto-generated event logs & snapshots
├── notebooks/
│   └── exploration.ipynb    # For experimenting with detection thresholds
├── tests/
│   └── test_basic.py        # Basic sanity tests
├── config.yaml               # All runtime settings
├── requirements.txt
├── .gitignore
└── LICENSE
```

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/surveillance-detection-cctv.git
cd surveillance-detection-cctv
pip install -r requirements.txt
```

### 2. Run on your webcam

```bash
python src/main.py --source 0
```

### 3. Run on a video file

```bash
python src/main.py --source data/sample_videos/sample.mp4
```

### 4. Run on a CCTV / RTSP stream

```bash
python src/main.py --source "rtsp://username:password@camera-ip:554/stream1"
```

### 5. (Optional) Use YOLOv8 instead of HOG

```bash
pip install ultralytics
python src/main.py --source 0 --model yolo
```

Press **q** to quit the live view.

## ⚙️ Configuration

Edit `config.yaml` to change:

- Detection model (`hog` or `yolo`)
- Confidence / motion sensitivity thresholds
- Region of interest (ROI) for detection
- Snapshot and logging behavior

## 📊 Event Logs

Every detection event is appended to `data/logs/events.csv` with columns:

```
timestamp, event_type, confidence, bbox, snapshot_path
```

This makes it easy to load into Excel/Power BI/Tableau for further analysis and reporting.

## 🛣️ Roadmap

- [ ] Add face recognition for authorized-personnel whitelisting
- [ ] Add email/SMS/Telegram alert integration
- [ ] Add multi-camera support with a simple dashboard
- [ ] Docker container for deployment on edge devices (Raspberry Pi / Jetson Nano)

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## 🙌 Acknowledgements

Built with [OpenCV](https://opencv.org/) and optionally [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
