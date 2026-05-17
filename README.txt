SafeGuard - Women Safety Detection System
A real-time AI-powered surveillance system that detects potential threats to women using gender classification and body pose analysis.

About the Project
SafeGuard is a minor project developed at Shri Vaishnav Institute of Information Technology. It is a real-time women safety monitoring system that uses computer vision and deep learning to detect potentially threatening situations in video feeds. The system identifies gender, draws proportional safety zones around women, and analyzes the body pose of nearby males to classify behavior as Normal, Defensive, or Threat.

The system is accessible through a clean web interface built with FastAPI, supporting both live webcam feeds and uploaded video files.

Team Members
Name | Role
Nishank Jain | Lead Developer — Backend, Detection Pipeline
Akshat Gupta | Model Training & Testing
Divyansh Bhand | Dataset collection and preprocessing
Arslaan Lohar | Hotspot Identification & Analysis

Institution: Shri Vaishnav Institute of Information Technology

Project Structure

WomanSafetyAnalysis/
|
├── main.py                  ← FastAPI server + detection pipeline
├── app.py                   ← Streamlit crime statistics dashboard
├── requirements.txt         ← Python dependencies
├── README.txt               ← This file
|
├── my_model/
|   └── my_model.pt          ← Custom trained YOLO gender model (add manually)
|
├── yolo26m-pose.pt          ← YOLO Pose model (place here)
|
├── templates/
|   └── index.html           ← Web UI frontend (FastAPI)
|
└── outputs/
    └── (screenshots saved here)

Getting Started

Prerequisites
  Python 3.10 or higher
  NVIDIA GPU recommended (CUDA) for real-time performance
  Webcam (optional, for live detection)

Installation

1. Install dependencies
   pip install -r requirements.txt

2. Place your trained gender model at:
   my_model/my_model.pt

3. Place the pose model at:
   yolo26m-pose.pt

Running the FastAPI Detection Server
   python main.py
   Then open: http://localhost:8000

Running the Streamlit Analytics Dashboard
   Place crimes_against_women_2001-2014.csv in the project root
   streamlit run app.py

Alert Colors
  Blue   → Monitoring — 1–2 women, no threat detected
  Green  → Safe — 3 or more women present
  Yellow → Warning — Defensive pose inside safety zone
  Red    → Danger — Threat pose detected near a woman

Configuration (top of main.py)
  GENDER_MODEL_PATH  = "my_model/my_model.pt"
  POSE_MODEL_PATH    = "yolo26m-pose.pt"
  MIN_THRESH         = 0.5      # confidence threshold
  INPUT_SIZE         = 320      # 320=faster, 640=more accurate
  ZONE_PADDING       = 1.6      # safety zone size multiplier