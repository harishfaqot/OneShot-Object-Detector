# One-Shot Object Detection System

A PyQt5 desktop application for **one-shot object detection** using YOLOv8. Capture a single image of an object via webcam, draw a bounding box, and automatically train a custom detection model with augmented data.

## Features

- **One-Shot Training** — Capture one image per object, draw a bounding box, and the system auto-generates 20 augmented variations (flip, brightness, noise, blur, HSV shift) for training.
- **Custom YOLOv8 Training** — Fine-tune YOLOv8n on your captured dataset with configurable epochs, batch size, and GPU support.
- **Real-Time Detection** — Detect trained objects live via webcam with on-screen bounding boxes and labels.
- **Object Counting** — Place a virtual counting line; objects crossing it are counted in real-time.
- **Class Management** — Add/remove classes, view training data stats, persist data across sessions.

## Requirements

- Python 3.8+
- Webcam
- NVIDIA GPU (optional, for faster training)

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/OneShot-Object-Detector.git
cd OneShot-Object-Detector

# Install dependencies
pip install ultralytics PyQt5 opencv-python numpy albumentations torch torchvision
```

**Note:** The base YOLOv8 model (`yolov8n.pt`) is downloaded automatically by Ultralytics on first run.

## Usage

```bash
python main.py
```

### One-Shot Training Tab

1. Point your webcam at an object and click **Capture & Freeze**.
2. Click and drag to draw a bounding box around the object.
3. Enter a class name (e.g., "scissors") and click **Save (Auto 20 variations)**.
4. Repeat for additional objects/classes.
5. Click **Start Training** to fine-tune YOLOv8 on your data.

### Real-Time Detection Tab

1. Click **Load Custom Model** and select `custom_model.pt` (or use the default).
2. Click **Start Detection** to begin real-time inference via webcam.
3. Use **Set Counting Line** to place a virtual line for object counting.

## How It Works

| Step | Description |
|------|-------------|
| Capture | Freeze a single webcam frame |
| Annotate | Draw a bounding box around the target object |
| Augment | 20 variants generated via `albumentations` (horizontal flip, brightness/contrast, HSV shift, gaussian noise, blur) |
| Train | YOLOv8n fine-tuned for 100 epochs (default) with 80/20 train/val split |
| Detect | Real-time inference with configurable confidence threshold (0.25) |
| Count | Objects crossing a virtual line are tallied per class |

## File Structure

```
OneShot-Object-Detector/
├── main.py                # Application entry point
├── custom_model.pt        # Trained model output
├── yolov8n.pt             # Base YOLOv8 model
├── yolo26n.pt             # Alternative base model
├── training_data/         # Captured images + annotations per class
├── dataset/               # YOLO-format dataset (auto-generated during training)
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── data.yaml
└── runs/                  # YOLO training logs and checkpoints
```
