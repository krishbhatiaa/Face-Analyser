🧠 Face Geometry Meme Engine

An explainable computer vision system disguised as a meme

This project analyzes facial geometry in real time using MediaPipe Face Mesh and produces a 0–100 interpretable score along with actionable feedback on pose, symmetry, and proportions.

It is not a beauty filter.
It is a geometry-consistency analyzer built for learning, experimentation, and fun.

🚀 Features

Real-time webcam face analysis

468-point facial landmark tracking

Scale-invariant geometric ratios

Soft scoring (no hard thresholds)

Symmetry-aware evaluation

Actionable improvement tips

Meme-ready architecture

🎯 What the Score Means

The score is out of 100 and represents:

How geometrically balanced and stable the face appears within the camera frame

It depends on:

Head alignment

Camera centering

Facial symmetry

Expression stability

Lighting conditions

It does not measure real-world attractiveness.

🧠 System Architecture
Webcam Frame
   ↓
Face Detection
   ↓
Facial Landmarks (468 pts)
   ↓
Geometric Feature Extraction
   ↓
Soft Normalized Scoring
   ↓
Explainable Feedback

🧪 Example Feedback

“Keep head straight and center the camera”

“Open eyes slightly or improve lighting”

“Relax jaw, avoid tight lips”

“Peak geometry detected 😈”

🛠️ Installation

Recommended Python version: 3.10 – 3.11

git clone https://github.com/your-username/face-geometry-meme-engine.git
cd face-geometry-meme-engine

python -m venv face_env
face_env\Scripts\activate

pip install -r requirements.txt

▶️ Run
python app.py


Press q or ESC to exit.

⚠️ Notes on Python Versions

Python 3.13 is not supported yet by OpenCV and MediaPipe.
Use Python 3.10 or 3.11 for stability.

📚 Learning Outcomes

This project demonstrates:

Feature engineering from raw landmarks

Scale normalization

Soft probabilistic scoring

Explainable AI logic

Real-time computer vision pipelines

🔮 Future Ideas

Best-frame tracking

Emotion → vehicle transformation

Meme scoring engine

ML-based regression model

Dataset logging + analysis

📜 Disclaimer

This project is for educational and entertainment purposes only.
No biometric identification or personal data storage is performed.
