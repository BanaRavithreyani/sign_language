## Sign Language Detection System

### 1. Project Overview
This project detects and recognizes hand gestures in real time using a webcam. It uses Streamlit for the frontend and Flask for the backend.

### 2. Features
- Live webcam with Start and Stop buttons.
- Detects hands using MediaPipe and OpenCV.
- Recognizes gestures using a TensorFlow CNN model.
- Displays gesture names and confidence percentages.
- Supports collecting images and training a custom model.
- Handles errors such as missing models and webcam issues.

### 3. Technologies Used
Python, Streamlit, Flask, OpenCV, MediaPipe, TensorFlow, Keras and NumPy.

### 4. Folder Structure
- `frontend/` – Streamlit application.
- `backend/` – Flask API and detection code.
- `backend/Data/` – Training images.
- `backend/Model/` – Trained model and labels.
- `images/` – Gesture reference images.
- `README.md` – Project instructions.

### 5. Installation
Install Python 3.10 or 3.11 and create separate virtual environments for the frontend and backend.

Install dependencies using:

```bash
pip install -r requirements.txt
```

### 6. Run the Project
Start the backend:

```bash
cd backend
python main.py
```

Start the frontend in another terminal:

```bash
cd frontend
streamlit run app.py
```

### 7. Model Training
Collect hand gesture images and save them in separate folders inside `backend/Data/`.

Collect images:

```bash
python data_processing.py --gesture Hello
```

Train the model:

```bash
python train_model.py --epochs 15
```

### 8. Expected Output
The application displays a webcam feed, detects hand gestures, and shows the predicted gesture name with a confidence percentage.
