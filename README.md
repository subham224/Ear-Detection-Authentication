# Ear-Detection-Authentication

An AI-powered biometric authentication system utilizing a deep learning ear-recognition model integrated with a Flask backend.

## Architecture
- **Backend:** Flask, SQLite3, TensorFlow/Keras
- **Frontend:** HTML5, TailwindCSS, Vanilla JS (MediaDevices API)
- **ML Model:** ResNet/Custom CNN `.h5` model generating feature embeddings.

## Installation & Setup
1. Clone the repository.
2. Ensure you have a valid `ear_biometric_model.h5` model in the root directory.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the application: `python app.py`

## Usage
- Navigate to `http://localhost:5000`.
- Grant webcam permissions to the browser.
- Register an account by capturing left and right ear profiles.
- Authenticate via the login portal using ear biometrics.