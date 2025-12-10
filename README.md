# Smart Object Detection Project

A real-time object detection system using OpenCV and YOLOv3-tiny. This project can detect 80 different objects (people, cars, dogs, etc.) in real-time using your webcam.

## Features

- Real-time object detection using webcam
- Detects 80 different object classes (COCO dataset)
- Fast and efficient YOLOv3-tiny model
- Configurable confidence and NMS thresholds
- Support for video files and static images (with code modifications)

## Prerequisites

- Python 3.6 or higher
- Webcam (for real-time detection)

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the required model files:**

   You need to download three files and place them in this project directory:

   - **yolov3-tiny.weights** (Model weights)
     - Download from: https://pjreddie.com/media/files/yolov3-tiny.weights
   
   - **yolov3-tiny.cfg** (Model configuration)
     - Download from: https://github.com/pjreddie/darknet/blob/master/cfg/yolov3-tiny.cfg
     - Right-click the "Raw" button and "Save As..." to download
   
   - **coco.names** (Class names)
     - Download from: https://github.com/pjreddie/darknet/blob/master/data/coco.names
     - Right-click the "Raw" button and "Save As..." to download

3. **Project structure should look like this:**
   ```
   ObjectDetector/
   ├── coco.names
   ├── detector.py              # Main script for webcam detection
   ├── detect_image.py          # Script for image detection
   ├── detect_video.py          # Script for video file detection
   ├── yolov3-tiny.cfg
   ├── yolov3-tiny.weights
   ├── requirements.txt
   ├── README.md                # User guide (this file)
   ├── TECHNICAL_OVERVIEW.md    # Detailed technical documentation
   ├── QUICK_REFERENCE.md       # Quick reference guide
   └── .gitignore
   ```

## Usage

### Real-time Detection (Webcam)

Simply run:
```bash
python detector.py
```

- The webcam feed will open in a window
- Press 'q' to quit

### Using a Video File

Use the dedicated video detection script:
```bash
python detect_video.py path/to/your/video.mp4
```

- Press 'q' to quit
- Press 'p' to pause/resume playback

### Using a Static Image

Use the dedicated image detection script:
```bash
python detect_image.py path/to/your/image.jpg
```

- The processed image will be displayed in a window
- Press any key to close
- The result will be automatically saved with "_detected" added to the filename

## Configuration

You can adjust the detection parameters in `detector.py`:

- `CONF_THRESHOLD = 0.5` - Confidence threshold (0.0 to 1.0). Higher values = fewer but more confident detections
- `NMS_THRESHOLD = 0.4` - Non-maximum suppression threshold. Controls overlapping box removal
- `INPUT_WIDTH = 416` - Input image width for the model
- `INPUT_HEIGHT = 416` - Input image height for the model

## Troubleshooting

- **Webcam not working**: Make sure your webcam is connected and not being used by another application
- **Model files not found**: Ensure all three model files (weights, cfg, names) are in the same directory as `detector.py`
- **Low FPS**: The YOLOv3-tiny model is optimized for speed, but performance depends on your hardware. You can reduce `INPUT_WIDTH` and `INPUT_HEIGHT` for faster processing (with some accuracy trade-off)

## Documentation

For detailed information about how this project works:

- **`TECHNICAL_OVERVIEW.md`** - Comprehensive technical documentation covering:
  - System architecture and data flow
  - Detailed algorithm explanations
  - Component breakdown
  - Performance specifications
  - Configuration options

- **`QUICK_REFERENCE.md`** - Quick reference guide with:
  - Simple explanations of how it works
  - Key concepts and terminology
  - Performance tips
  - Troubleshooting guide

## License

This project uses the YOLOv3-tiny model which is part of the Darknet framework by Joseph Redmon.

