#  Warhammer Miniature Detection System

Real-time detection and tracking system for Warhammer 40,000 miniatures using YOLOv8 and OpenCV.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)

##  Overview

This project implements a computer vision system that:
- **Detects** 6 types of Warhammer 40,000 miniatures in real-time
- **Tracks** miniatures across frames with persistent IDs
- **Calibrates** board perspective for accurate position mapping
- **Visualizes** miniature positions on a digital 2D board

##  Supported Miniatures

| Class | Faction |
|-------|---------|
| Infernus Marine | Space Marines |
| Terminator Marine | Space Marines |
| Termagant | Tyranids |
| Von Ryan's Leaper | Tyranids |
| Psychophage | Tyranids |
| Winged Tyranid Prime | Tyranids |

##  Model Performance

| Metric | Value |
|--------|-------|
| mAP@0.5 | 99.3% |
| Precision | 97.3% |
| Recall | 94.9% |
| FPS | ~20 |

##  Tech Stack

- **Detection**: YOLOv8s (Ultralytics)
- **Image Processing**: OpenCV
- **Data Augmentation**: Albumentations
- **Numerical Operations**: NumPy

## Project Structure
```
├── main_app_kompletna.py          # Main application
├── robienie-zdjec.py              # Image capture script
├── augumentacja_datasetu.py       # Data augmentation script
├── analiza_datasetu.py            # Dataset analysis script
├── requirements.txt               # Python dependencies
└── runs/                          # Training results & model weights
```

## Installation
```bash
# Clone repository
git clone https://github.com/Myjem/warhammer-miniature-detection.git
cd warhammer-miniature-detection

# Install dependencies
pip install ultralytics opencv-python numpy albumentations
```

##  Usage

### Run the main application
```bash
python main_app_kompletna.py
```

### Controls
- **Click** on 4 corners to calibrate the board
- **R** - Reset calibration
- **G** - Toggle grid overlay
- **T** - Toggle tracking IDs
- **Q** - Quit

##  Screenshots

<img width="1125" height="703" alt="PoprawneWykrycie" src="https://github.com/user-attachments/assets/110d3e85-3729-43ed-a0e4-552356d03914" />

<img width="592" height="597" alt="CyfrowaSiatka" src="https://github.com/user-attachments/assets/cfcd3337-bbb3-436f-b70a-dd49f7f4ac52" />

### Camera View with Detections
*Detection bounding boxes with class labels and confidence scores*

### Digital Board View
*2D representation of miniature positions on the game board*

##  About

This project was developed as an engineering thesis at Wrocław University of Science and Technology, Faculty of Information and Communication Technology.

**Author**: Wiktor Siepka  

##  License

This project is available for educational purposes.
