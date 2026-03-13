import os
import base64
import sqlite3
import numpy as np
import cv2
import tensorflow as tf
import urllib.request # ADD THIS LINE

from io import BytesIO
from PIL import Image
from flask import Flask, app, render_template, request, redirect, session
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------
# Flask Setupwq
# -------------------------------

# app = Flask(__name__)
app = Flask(__name__, static_folder='uploads')
app.secret_key = "ear_biometric_secret"

# Add this line to allow larger payloads (16 MB limit)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# -------------------------------
# Load Ear Recognition Model
# -------------------------------

# -------------------------------
# Load Haar Cascades for Ear Detection
# -------------------------------
# # LEFT_EAR_CASCADE_PATH = "haarcascade_mcs_leftear.xml"
# # RIGHT_EAR_CASCADE_PATH = "haarcascade_mcs_rightear.xml"
# LEFT_EAR_CASCADE_PATH = "haarcascade_mcs_leftear.xml"
# RIGHT_EAR_CASCADE_PATH = "haarcascade_mcs_rightear.xml"

# # Auto-download the Haar Cascades if you don't have them
# # if not os.path.exists(LEFT_EAR_CASCADE_PATH):
# #     print("Downloading Left Ear Cascade...")
# #     urllib.request.urlretrieve("https://raw.githubusercontent.com/opencv/opencv_contrib/master/modules/objdetect/src/cascades/haarcascade_mcs_leftear.xml", LEFT_EAR_CASCADE_PATH)

# # if not os.path.exists(RIGHT_EAR_CASCADE_PATH):
# #     print("Downloading Right Ear Cascade...")
# #     urllib.request.urlretrieve("https://raw.githubusercontent.com/opencv/opencv_contrib/master/modules/objdetect/src/cascades/haarcascade_mcs_rightear.xml", RIGHT_EAR_CASCADE_PATH)

# # Auto-download the Haar Cascades if you don't have them
# if not os.path.exists(LEFT_EAR_CASCADE_PATH):
#     print("Downloading Left Ear Cascade...")
#     urllib.request.urlretrieve("https://raw.githubusercontent.com/PacktPublishing/OpenCV-3-x-with-Python-By-Example/master/Chapter04/cascade_files/haarcascade_mcs_leftear.xml", LEFT_EAR_CASCADE_PATH)

# if not os.path.exists(RIGHT_EAR_CASCADE_PATH):
#     print("Downloading Right Ear Cascade...")
#     urllib.request.urlretrieve("https://raw.githubusercontent.com/PacktPublishing/OpenCV-3-x-with-Python-By-Example/master/Chapter04/cascade_files/haarcascade_mcs_rightear.xml", RIGHT_EAR_CASCADE_PATH)

# left_ear_cascade = cv2.CascadeClassifier(LEFT_EAR_CASCADE_PATH)
# right_ear_cascade = cv2.CascadeClassifier(RIGHT_EAR_CASCADE_PATH)

# def extract_ear(img):
#     """Detects an ear in the image and crops it. Returns None if no ear is found."""
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
#     # Try detecting a left ear
#     ears = left_ear_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(50, 50))
    
#     # If no left ear, try right ear
#     if len(ears) == 0:
#         ears = right_ear_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(50, 50))
        
#     if len(ears) > 0:
#         # Get the bounding box of the first detected ear
#         (x, y, w, h) = ears[0]
        
#         # Add a small padding around the ear
#         padding = 15
#         y1 = max(0, y - padding)
#         y2 = min(img.shape[0], y + h + padding)
#         x1 = max(0, x - padding)
#         x2 = min(img.shape[1], x + w + padding)
        
#         cropped_ear = img[y1:y2, x1:x2]
#         print("[DEBUG] Ear Detected and Cropped Successfully!")
#         return cropped_ear
        
#     print("[DEBUG] No Ear Detected in Frame.")
#     return None

# -------------------------------
# Load Haar Cascades for Ear Detection
# -------------------------------
# LEFT_EAR_CASCADE_PATH = "haarcascade_mcs_leftear.xml"
# RIGHT_EAR_CASCADE_PATH = "haarcascade_mcs_rightear.xml"

# # Official OpenCV master repository URLs
# URL_LEFT = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_mcs_leftear.xml"
# URL_RIGHT = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_mcs_rightear.xml"

# # Auto-download. The size check (< 10000 bytes) ensures we overwrite any corrupted 404 HTML pages!
# if not os.path.exists(LEFT_EAR_CASCADE_PATH) or os.path.getsize(LEFT_EAR_CASCADE_PATH) < 10000:
#     print("Downloading Left Ear Cascade from official OpenCV repo...")
#     urllib.request.urlretrieve(URL_LEFT, LEFT_EAR_CASCADE_PATH)

# if not os.path.exists(RIGHT_EAR_CASCADE_PATH) or os.path.getsize(RIGHT_EAR_CASCADE_PATH) < 10000:
#     print("Downloading Right Ear Cascade from official OpenCV repo...")
#     urllib.request.urlretrieve(URL_RIGHT, RIGHT_EAR_CASCADE_PATH)

# left_ear_cascade = cv2.CascadeClassifier(LEFT_EAR_CASCADE_PATH)
# right_ear_cascade = cv2.CascadeClassifier(RIGHT_EAR_CASCADE_PATH)

# def extract_ear(img):
#     """Detects an ear in the image and crops it. Returns None if no ear is found."""
#     # FAILSAFE: If the XMLs are still corrupt, return None instead of crashing the server
#     if left_ear_cascade.empty() or right_ear_cascade.empty():
#         print("[ERROR] Ear cascades failed to load safely!")
#         return None
        
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
#     # Try detecting a left ear
#     ears = left_ear_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(50, 50))
    
#     # If no left ear, try right ear
#     if len(ears) == 0:
#         ears = right_ear_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(50, 50))
        
#     if len(ears) > 0:
#         # Get the bounding box of the first detected ear
#         (x, y, w, h) = ears[0]
        
#         # Add a small padding around the ear
#         padding = 15
#         y1 = max(0, y - padding)
#         y2 = min(img.shape[0], y + h + padding)
#         x1 = max(0, x - padding)
#         x2 = min(img.shape[1], x + w + padding)
        
#         cropped_ear = img[y1:y2, x1:x2]
#         print("[DEBUG] Ear Detected and Cropped Successfully!")
#         return cropped_ear
        
#     print("[DEBUG] No Ear Detected in Frame.")
#     return None



model = tf.keras.models.load_model("ear_biometric_model.h5")

embedding_model = tf.keras.Model(
    inputs=model.input,
    outputs=model.layers[-3].output
)


# -------------------------------
# Database Setup
# -------------------------------

conn = sqlite3.connect("database.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users(
id INTEGER PRIMARY KEY AUTOINCREMENT,
name TEXT,
email TEXT,
phone TEXT,
left_embedding BLOB,
right_embedding BLOB,
left_image TEXT,
right_image TEXT
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS files(
id INTEGER PRIMARY KEY AUTOINCREMENT,
user_id INTEGER,
file_name TEXT,
file_path TEXT
)
""")

conn.commit()


# -------------------------------
# Image Functions
# -------------------------------

def decode_image(base64_string):

    encoded = base64_string.split(",")[1]

    img = base64.b64decode(encoded)

    img = Image.open(BytesIO(img))

    img = np.array(img)

    # Fix RGBA problem
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    return img


def preprocess(img):

    img = cv2.resize(img, (224,224))

    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    return img


# def get_embedding(img):

#     img = preprocess(img)

#     emb = embedding_model.predict(img)

#     return emb

# def get_embedding(img):
#     # 1. First, try to find and crop the ear from the webcam frame
#     cropped_ear = extract_ear(img)
    
#     # 2. If no ear is found (e.g., pointing at a ceiling), return None immediately
#     if cropped_ear is None:
#         return None
        
#     # 3. If an ear IS found, process it and send to the AI
#     processed_img = preprocess(cropped_ear)
#     emb = embedding_model.predict(processed_img)
#     return emb

def get_embedding(img):
    # 1. Grab the dimensions of the webcam image
    h, w, _ = img.shape
    
    # 2. Calculate a square crop in the exact center (taking up 60% of the frame)
    crop_size = int(min(h, w) * 0.6) 
    
    y1 = (h - crop_size) // 2
    y2 = y1 + crop_size
    x1 = (w - crop_size) // 2
    x2 = x1 + crop_size
    
    # 3. Slice the image to remove the background (the room, ceiling, etc.)
    cropped_center = img[y1:y2, x1:x2]
    
    # 4. Pass ONLY the center square to the AI Model
    processed_img = preprocess(cropped_center)
    emb = embedding_model.predict(processed_img)
    return emb


# def verify(new_emb, stored_emb):

#     similarity = cosine_similarity(new_emb, stored_emb)

#     return similarity[0][0] > 0.85
def verify(new_emb, stored_emb):
    similarity = cosine_similarity(new_emb, stored_emb)
    
    score = similarity[0][0]
    print(f"\n[DEBUG] AI Similarity Score: {score:.4f}") # This will print to your terminal!
    
    # Increase the threshold from 0.85 (85%) to 0.96 (96%)
    return score > 0.96


# -------------------------------
# Routes
# -------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# -------------------------------
# Register User
# -------------------------------

@app.route("/register", methods=["GET","POST"])
def register():

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"]
        phone = request.form["phone"]

        left_img = decode_image(request.form["left_ear"])
        right_img = decode_image(request.form["right_ear"])

        left_embedding = get_embedding(left_img)
        right_embedding = get_embedding(right_img)

        left_path = f"{UPLOAD_FOLDER}/{name}_left.png"
        right_path = f"{UPLOAD_FOLDER}/{name}_right.png"

        cv2.imwrite(left_path, left_img)
        cv2.imwrite(right_path, right_img)

        cursor.execute("""
        INSERT INTO users
        (name,email,phone,left_embedding,right_embedding,left_image,right_image)
        VALUES(?,?,?,?,?,?,?)
        """,
        (name,email,phone,
         left_embedding.tobytes(),
         right_embedding.tobytes(),
         left_path,
         right_path)
        )

        conn.commit()

        user_id = cursor.lastrowid

        session["user_id"] = user_id

        return redirect("/dashboard")

    return render_template("register.html")


# -------------------------------
# Login
# -------------------------------

# @app.route("/login", methods=["GET","POST"])
# def login():

#     if request.method == "POST":

#         name = request.form["name"]
#         email = request.form["email"]
#         phone = request.form["phone"]

#         img = decode_image(request.form["ear"])

#         new_embedding = get_embedding(img)

#         cursor.execute(
#         "SELECT id,left_embedding,right_embedding FROM users WHERE name=? AND email=? AND phone=?",
#         (name,email,phone)
#         )

#         user = cursor.fetchone()

#         if user is None:
#             return "User Not Found"

#         user_id, left_db, right_db = user

#         # left_db = np.frombuffer(left_db).reshape(1,-1)
#         # right_db = np.frombuffer(right_db).reshape(1,-1)

#         # Force the buffer to decode as float32 to maintain the 512 embedding size
#         left_db = np.frombuffer(left_db, dtype=np.float32).reshape(1,-1)
#         right_db = np.frombuffer(right_db, dtype=np.float32).reshape(1,-1)

#         if verify(new_embedding,left_db) or verify(new_embedding,right_db):

#             session["user_id"] = user_id

#             return redirect("/dashboard")

#         else:

#             return "Ear Authentication Failed"

#     return render_template("login.html")

@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"]
        phone = request.form["phone"]

        img = decode_image(request.form["ear"])

        # 1. Get the embedding (this will now use the OpenCV cropper first)
        new_embedding = get_embedding(img)

        # 2. SAFETY CHECK: Reject immediately if OpenCV couldn't find an ear
        # if new_embedding is None:
        #     return "Authentication Failed: No human ear detected in the image."

        cursor.execute(
        "SELECT id,left_embedding,right_embedding FROM users WHERE name=? AND email=? AND phone=?",
        (name,email,phone)
        )

        user = cursor.fetchone()

        if user is None:
            return "User Not Found"

        user_id, left_db, right_db = user

        # Force the buffer to decode as float32 to maintain the 512 embedding size
        left_db = np.frombuffer(left_db, dtype=np.float32).reshape(1,-1)
        right_db = np.frombuffer(right_db, dtype=np.float32).reshape(1,-1)

        if verify(new_embedding,left_db) or verify(new_embedding,right_db):

            session["user_id"] = user_id

            return redirect("/dashboard")

        else:

            return "Ear Authentication Failed"

    return render_template("login.html")


# -------------------------------
# Dashboard
# -------------------------------

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return redirect("/login")

    user_id = session["user_id"]

    cursor.execute(
        "SELECT name,email,phone,left_image,right_image FROM users WHERE id=?",
        (user_id,)
    )

    user = cursor.fetchone()

    cursor.execute(
        "SELECT file_name,file_path FROM files WHERE user_id=?",
        (user_id,)
    )

    files = cursor.fetchall()

    return render_template(
        "dashboard.html",
        name=user[0],
        email=user[1],
        phone=user[2],
        left_image=user[3],
        right_image=user[4],
        files=files
    )


# -------------------------------
# File Upload
# -------------------------------

@app.route("/upload", methods=["POST"])
def upload():

    if "user_id" not in session:
        return redirect("/login")

    user_id = session["user_id"]

    file = request.files["file"]

    path = os.path.join(UPLOAD_FOLDER, file.filename)

    file.save(path)

    cursor.execute(
    "INSERT INTO files(user_id,file_name,file_path) VALUES(?,?,?)",
    (user_id,file.filename,path)
    )

    conn.commit()

    return redirect("/dashboard")


# -------------------------------
# Logout
# -------------------------------

@app.route("/logout")
def logout():

    session.clear()

    return redirect("/")


# -------------------------------
# Run Server
# -------------------------------

if __name__ == "__main__":

    app.run(debug=True)