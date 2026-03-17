# Driver Drowsiness Detection Workshop
I plan to eventually demonstrate this on a ESP32-S3-EYE, for a live demonstration and a demo of the applications of ML, and intersections of hardware and ML. 

This repository contains a complete, end-to-end machine learning workshop for building a real-time driver drowsiness detector.

Students will:
- train an image classifier with transfer learning (MobileNetV2)
- evaluate model performance during training
- run live webcam inference with OpenCV
- observe how temporal alert logic reduces false alarms

The project is based on the Kaggle Driver Drowsiness Dataset (DDD):
`https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd`

## Who This Is For

- University students learning practical computer vision and deep learning
- Instructors running an applied ML lab or workshop
- Anyone who wants a simple but realistic real-time ML demo

## Project Layout

```text
ml-ws/
|- data/                   # Dataset location (auto-downloaded by train.py)
|- models/                 # Saved model and training plots
|- notebooks/
|  `- workshop.ipynb       # Guided workshop notebook
|- src/
|  |- train.py             # Training pipeline
|  `- detect.py            # Real-time webcam detection
|- requirements.txt
`- README.md
```

## Prerequisites

- Python 3.10+ (tested with Python 3.13 in this workspace)
- A webcam
- Internet connection for first-time dataset download
- Kaggle account with API token

## Setup

### 1. Clone and enter the project

```bash
git clone <your-repo-url>
cd ml-ws
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Kaggle credentials

1. Go to `https://www.kaggle.com/account`
2. In the API section, click `Create New Token`
3. Move the downloaded `kaggle.json` file to:

- Windows: `C:\Users\<your-user>\.kaggle\kaggle.json`
- macOS/Linux: `~/.kaggle/kaggle.json`

## Running The Workshop

### Option A: Notebook-first flow (recommended for students)

1. Open `notebooks/workshop.ipynb`
2. Run the cells step by step
3. Use the notebook for discussion, then run scripts for full training and demo

### Option B: Script-first flow

Train the model:

```bash
python src/train.py
```

This script will:
- download the DDD dataset (first run only)
- prepare train/validation generators with augmentation
- train MobileNetV2 transfer learning model
- save best model to `models/drowsiness_model.keras`
- save training curves to `models/training_curves.png`

Then run real-time detection:

```bash
python src/detect.py
```

Controls:
- Press `Q` to quit the webcam window.

## What The Detection App Shows

- Face detection with OpenCV Haar cascade
- Predicted state: `ACTIVE` or `DROWSY`
- Confidence bar
- Alert charge meter (temporal logic)
- FPS counter
- Audio alert when drowsiness persists long enough

## Model Summary

- Backbone: MobileNetV2 (`imagenet` pretrained, initially frozen)
- Head: GlobalAveragePooling -> Dense(128, relu) -> Dropout(0.5) -> Dense(1, sigmoid)
- Loss: binary cross-entropy
- Optimizer: Adam (`1e-4`)

## Expected Runtime

- First run is slower because dataset download is large
- Training can take 15-30 minutes (or more) on CPU-only laptops
- Webcam inference runs in real time on standard machines

## Troubleshooting

### Kaggle download fails

- Confirm `kaggle.json` is in the correct `.kaggle` folder for your OS
- Confirm internet access and Kaggle account API access

### No space left on device

- Free additional disk space and rerun `python src/train.py`
- The dataset archive and extracted files require multiple GB

### Camera cannot be opened

- Close other apps using the webcam
- In `src/detect.py`, try changing `CAMERA_INDEX` from `0` to `1` or `2`

### No GPU warning on Windows

- This is expected with TensorFlow on native Windows for recent versions
- CPU training still works correctly

## Workshop Deliverables

After a successful run, you should have:
- `models/drowsiness_model.keras`
- `models/training_curves.png`
- a working live demo via `python src/detect.py`

## License And Use

Use this repository for educational workshops, student projects, and demonstrations.
If you publish results, cite the dataset source and mention this workshop codebase.
