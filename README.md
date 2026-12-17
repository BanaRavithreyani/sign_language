# Sign Language Detection System

## 1. Project Introduction
The Sign Language Detection System recognizes hand gestures from a live webcam feed in real time. It separates the **Streamlit frontend** (webcam capture and user interface) from the **Flask/TensorFlow backend** (hand detection, cropping, resizing, and gesture classification).

## 2. Features
- Real-time webcam streaming with Start and Stop camera controls
- Hand detection and bounding box extraction using MediaPipe and `cvzone`
- Gesture classification using a TensorFlow/Keras CNN model (`keras_model.h5`)
- Supported gestures list with optional reference images from `images/`
- Built-in dataset collection script (`backend/data_processing.py`) and model training script (`backend/train_model.py`)
- Clear error handling for missing models, missing datasets, unreachable backend, and webcam permission issues

## 3. Technologies Used
- **Python**
- **Streamlit** (Frontend UI)
- **Flask** (Backend REST API)
- **OpenCV** (Video capture and image processing)
- **cvzone & MediaPipe** (Hand detection)
- **TensorFlow / Keras** (Model training and inference)
- **NumPy** (Array operations)

## 4. Project Folder Structure
```text
Sign_Language-main/
│
├── frontend/
│   ├── app.py
│   └── requirements.txt
│
├── backend/
│   ├── main.py
│   ├── detection.py
│   ├── data_processing.py
│   ├── train_model.py
│   ├── requirements.txt
│   │
│   ├── Model/
│   │   ├── keras_model.h5      # Generated after training (or placed manually)
│   │   └── labels.txt          # Generated after training
│   │
│   └── Data/                   # Training images organized by gesture folder
│
├── images/                     # Optional gesture reference images (e.g. hello.jpg)
│
├── README.md
└── .gitignore
```

## 5. Installation Steps

### Prerequisites
- Python 3.10 or 3.11 installed and added to `PATH`
- A working webcam

### Install Backend Dependencies
```powershell
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Install Frontend Dependencies
Open a second terminal from the project root:
```powershell
cd frontend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 6. How to Run the Backend
From the `backend/` folder (with its virtual environment activated):
```powershell
python main.py
```
The backend server starts at `http://127.0.0.1:8000` with endpoints:
- `GET /health` – Service and model status
- `GET /gestures` – Supported gesture list
- `POST /predict` – Hand detection and gesture prediction
- `POST /reload` – Reload `Model/keras_model.h5` and `Model/labels.txt`

## 7. How to Run the Frontend
From the `frontend/` folder (with its virtual environment activated and the backend running):
```powershell
streamlit run app.py
```
Open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

## 8. Dataset and Model Setup
This repository does not ship a pre-trained model. If `backend/Model/keras_model.h5` is missing, the app will still detect hands and clearly notify you that a trained model is required for classification.

### Step 1: Collect or Add Training Images
Create one subfolder per gesture inside `backend/Data/`:
```text
backend/Data/
├── Hello/
│   ├── Image_1.jpg
│   └── ...
├── Yes/
│   ├── Image_1.jpg
│   └── ...
└── No/
```
You can collect 300x300 cropped hand samples directly using your webcam:
```powershell
cd backend
python data_processing.py --gesture Hello
```
Press `s` to save a frame when your hand is detected, and `q` to quit. Repeat for each gesture class (at least 2 classes are required).

### Step 2: Train the Model
```powershell
cd backend
python train_model.py --epochs 15
```
This trains a Keras CNN classifier and writes:
- `backend/Model/keras_model.h5`
- `backend/Model/labels.txt`

### Step 3: Optional Reference Images
Place reference gesture images in `images/` named in lowercase with underscores (for example: `images/hello.jpg`, `images/i_love_you.png`) to display thumbnails next to each gesture in the sidebar list.

## 9. Expected Output
- **Backend running**: Console logs showing Flask listening on `http://127.0.0.1:8000`.
- **Frontend running**: A clean Streamlit page titled **Sign Language Detection System** showing the supported gestures list on the left and the webcam stream with **Start Camera** and **Stop Camera** buttons on the right.
- **Live prediction**: When a hand is shown to the webcam and a trained model is loaded, a green bounding box surrounds the hand with the predicted gesture name and confidence percentage displayed on the video feed and below it.
