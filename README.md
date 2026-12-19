# ISL Meet — Indian Sign Language Recognition

A real-time Indian Sign Language recognition system built using Python, OpenCV, MediaPipe and LSTM neural networks. Recognizes six gestures commonly used in video-conferencing contexts.

## Features
- Recognizes Yes, No, Question, Repeat, OK and Wait.
- Extracts 21 hand landmarks (63 coordinates) per frame.
- Uses 30-frame sequences and a two-layer LSTM model.
- Achieved **94.44% test accuracy**.
- Includes speech output and emotion detection.

## Tech Stack
Python 3.11, OpenCV, MediaPipe, TensorFlow/Keras, NumPy, scikit-learn, Matplotlib, DeepFace, gTTS and pygame.

## Project Structure
- `data_collection.py` — gesture data collection
- `train.py` — LSTM model training
- `test_new.py` — real-time recognition
- `isl_model.keras` — trained model
- `hand_landmarker.task` — MediaPipe hand landmark model
- `ISL_Data/` — gesture dataset
- `requirements.txt` — dependencies

## Setup

Clone the repository:

```bash
git clone https://github.com/Shaangupta28/Indian-Sign-Language-Recognition.git
cd Indian-Sign-Language-Recognition
```

Create a virtual environment and install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**1. Collect data**

```bash
python data_collection.py
```
Change `CURRENT_SIGN` in the script to select the gesture. Uses webcam index 0.

**2. Train the model**

```bash
python train.py
```

**3. Run real-time recognition**

```bash
python test_new.py
```
Uses webcam index 1. Change the camera index in the script if needed.

## Model Details

| Parameter | Value |
|---|---|
| Architecture | Two-layer LSTM |
| Input shape | 30 frames × 63 features |
| Gestures | 6 |
| Dataset | 720 sequences |
| Test accuracy | 94.44% |

## Team

**Yuvraj Dhamija** (2023UCS1684)

**Shaan Gupta** (2023UCS1674)

**Shiv Banafar** (2023UCS1639)


Jointly developed as a sixth-semester major project at Netaji Subhas University of Technology (NSUT).

## Reference

Wang, Y., Jiang, W., & Li, D. (2025). *Sign Language Translator System Using Computer Vision and LSTM Neural Networks*. https://doi.org/10.4018/ijitsa.388648
