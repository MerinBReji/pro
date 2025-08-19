from flask import Flask, render_template, request, redirect, url_for, jsonify, make_response, Response
import sqlite3
import os
import json
import cv2
import numpy as np
from ultralytics import YOLO
import math
import face_recognition
import datetime  # Import datetime for timestamp handling
from __future__ import absolute_import
from __future__  import division
from __future__ import print_function
import tensorflow as tf
import numpy as np
from skimage.io import imread
from skimage.transform import resize
import cv2
import numpy as np
import os
from PIL import Image
from io import BytesIO
import time
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import  Dropout, Dense, Flatten, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import categorical_crossentropy
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from collections import deque

def model_wep(wgts='model_weights.hdfs'):
    layers = tf.keras.layers
    models = tf.keras.models
    losses = tf.keras.losses
    optimizers = tf.keras.optimizers
    metrics = tf.keras.metrics
    num_classes = 2
    cnn = models.Sequential()
    input_shapes=(160,160,3)
    np.random.seed(1234)
    vg19 = tf.keras.applications.vgg19.VGG19
    base_model = vg19(include_top=False,weights='imagenet',input_shape=(160, 160,3))
    cnn = models.Sequential()
    cnn.add(base_model)
    cnn.add(layers.Flatten())
    model = models.Sequential()
    model.add(layers.TimeDistributed(cnn,  input_shape=(30, 160, 160, 3)))
    model.add(layers.LSTM(30 , return_sequences= True))
    model.add(layers.TimeDistributed(layers.Dense(90)))
    model.add(layers.Dropout(0.1))
    model.add(layers.GlobalAveragePooling1D())
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation="sigmoid"))
    adam = optimizers.Adam(lr=0.0005, beta_1=0.9, beta_2=0.999, epsilon=1e-08)
    model.load_weights(wgts)
    rms = optimizers.RMSprop()
    model.compile(loss='binary_crossentropy', optimizer=adam, metrics=["accuracy"])
    return model

model_wep=model_wep()

prev_letter = ""
label = ''
global video
video = None
global letter
letter = ''
global word
word = ''
global sentence
sentence = ''

model = YOLO("weap_yolo.pt")
classNames = ['Gun', 'Knife', "No Weapons"]

KNOWN_FACES_DIR = 'dataset'

TOLERANCE = 0.6
FRAME_THICKNESS = 3
FONT_THICKNESS = 2
MODEL = 'hog'

print('Loading known faces...')
known_faces = []
known_names = []

for filename in os.listdir(KNOWN_FACES_DIR):
    image = face_recognition.load_image_file(f'{KNOWN_FACES_DIR}/{filename}')
    face_location = face_recognition.face_locations(image, model=MODEL)
    encoding = face_recognition.face_encodings(image, face_location)[0]
    known_faces.append(encoding)
    name = filename.split(".")[0]
    known_names.append(name)

app = Flask(__name__)

DATABASE = 'db.sqlite3'
global user_answers
user_answers = []

def get_db_connection():
    """Establish a connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def initialize_database():
    """Create the database and tables if they do not exist."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    # Create questions table if not exists
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS loginCred (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            options TEXT
        )
    ''')
    # Create logs table if not exists
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT NOT NULL,
            name TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()
    print("Database and tables created successfully!")

def maybe_log_event(event_type, event_name):
    """Log an event if it hasn't been logged in the last 2 minutes."""
    if event_name in ["No Weapons", "Unknown", "No Face"]:
        return  # Skip invalid entries
    
    conn = get_db_connection()
    cursor = conn.cursor()
    # Check the last log entry for this event
    cursor.execute('''
        SELECT timestamp FROM logs 
        WHERE type = ? AND name = ?
        ORDER BY timestamp DESC 
        LIMIT 1
    ''', (event_type, event_name))
    last_log = cursor.fetchone()
    conn.close()
    
    now = datetime.datetime.now()
    
    if last_log:
        last_time = datetime.datetime.strptime(last_log['timestamp'], '%Y-%m-%d %H:%M:%S')
        # print((last_time - now).total_seconds())
        if (last_time - now).total_seconds() < 60000:
            return  # Cooldown not expired
    
    # Insert new log entry
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO logs (type, name) 
        VALUES (?, ?)
    ''', (event_type, event_name))
    conn.commit()
    conn.close()

@app.route('/')
def index():
    global user_answers
    user_answers = []
    return render_template('index2.html')


@app.route('/video_call')
def video_call():
    return render_template('interAna.html')

@app.route('/video_call1')
def video_call1():
    return render_template('interAna1.html')

@app.route('/video_call2')
def video_call2():
    return render_template('interAna1.html')

@app.route('/release_video')
def release_video():
    global video
    """Release the video capture object."""
    global video
    if video is not None and video.isOpened():
        video.release()
    return jsonify({'status': 'Video source released successfully.'})
def process_frames():
    global video
    video = None
    global letter, word, sentence
    video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    count = 0
    letter = ''
    prev_letter = "No Weapon Found"
    letter = "No Weapons"
    
    try:
        while True:
            detected_weapons = set()
            success, image = video.read()
            results = model(image, stream=True, verbose=False)
            
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    confidence = math.ceil((box.conf[0] * 100)) / 100
                    if confidence > 0.8:
                        cls = int(box.cls[0])
                        detected_weapons.add(cls)
                        # Draw bounding box and label
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 3)
                        cv2.putText(image, classNames[cls], (x1, y1-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        letter = classNames[cls]
                        
            
            # Log detected weapons
            for cls in detected_weapons:
                if cls in [0, 1]:  # Only Gun and Knife
                    maybe_log_event('weapon', classNames[cls])
            
            current_letter = classNames[cls] if detected_weapons else "No Weapons"
            # Update word and sentence logic (existing code)
            if prev_letter == letter:
                count += 1
            else:
                count = 0
            if count > 5:
                word = letter
            sentence = str(count)
            prev_letter = letter
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + cv2.imencode('.jpg', image)[1].tobytes() + b'\r\n\r\n')
    except Exception as e:
        print(f"Error in process_frames: {e}")
    finally:
        video.release()

def process_frames1():
    global video
    video = None
    global letter, word, sentence
    video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    while True:
        success, image = video.read()
        face_locations = face_recognition.face_locations(image, model=MODEL)
        face_encodings = face_recognition.face_encodings(image, face_locations)
        face_names = []
        name = "No Face"  # Default if no faces
        
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(known_faces, face_encoding, TOLERANCE)
            name = "Unknown"
            face_distances = face_recognition.face_distance(known_faces, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_names[best_match_index]
            face_names.append(name)
        
        # Log recognized faces
        for name in face_names:
            if name not in ["Unknown", "No Face"]:
                maybe_log_event('face', name)
        
        # Draw bounding boxes and labels (existing code)
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            cv2.rectangle(image, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.rectangle(image, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            cv2.putText(image, name, (left + 6, bottom - 6), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)
        
        letter = name if face_names else "No Face"
        # Update word and sentence logic (existing code)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + cv2.imencode('.jpg', image)[1].tobytes() + b'\r\n\r\n')
        
def process_frames2():
    global letter, word, sentence
    path='/violence/1.avi'
    Q = deque(maxlen=128)
    vs = cv2.VideoCapture(path, cv2.CAP_DSHOW)
    fps = vs.get(cv2.CAP_PROP_FPS)
    writer = None
    (W, H) = (None, None)
    prelabel = ''
    ok = 'Normal'
    okk='violence'
    i=0
    frames = np.zeros((30, 160, 160, 3), dtype=np.float)
    datav = np.zeros((1, 30, 160, 160, 3), dtype=np.float)
    frame_counter=0
    while True:
        try:
            (grabbed, frm) = vs.read()
            frame_counter=vs.get(cv2.CAP_PROP_POS_FRAMES);
            if not grabbed:
                break

            if W is None or H is None:
                (H, W) = frm.shape[:2]

            output = frm.copy()
            while i < 30:
                rval, frame = vs.read()
                frame_counter +=1
                if frame_counter == vs.get(cv2.CAP_PROP_FRAME_COUNT):
                    frame_counter = 0 #Or whatever as long as it is the same as next line
                    vs.set(cv2.CAP_PROP_POS_FRAMES, frame_counter)
                frame = resize(frame,(160,160,3))
                frame = np.expand_dims(frame,axis=0)
                if(np.max(frame)>1):
                    frame = frame/255.0
                frames[i][:] = frame
                i +=1

            datav[0][:][:] =frames
            preds = model.predict(datav)
            prediction = preds.argmax(axis=0)
            Q.append(preds)
            results = np.array(Q).mean(axis=0)
            print('Results = ', results)
            maxprob = np.max(results)
            print('Maximun Probability = ', maxprob)
            i = np.argmax(results)
            rest = 1 - maxprob

            diff = (maxprob) - (rest)
            print('Difference of prob ', diff)
            th = 100
            if diff > .80:
                th = diff
            if (preds[0][1]) < th:
                text = "Alert : {} - {:.2f}%".format((ok), 100 - (maxprob * 100))
                cv2.putText(output, text, (35, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 255, 0), 5)
            else:
                text = "Alert : {} - {:.2f}%".format((okk), maxprob * 100)
                cv2.putText(output, text, (35, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 255), 5)
            # if writer is None:
            #     fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            #     writer = cv2.VideoWriter('result.avi', fourcc, 27.0,(W, H), True)
            # writer.write(output)
            cv2.imshow("Output", output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
        except:
            break
        letter = text
        # Update word and sentence logic (existing code)
        yield (b'--output\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + cv2.imencode('.jpg', image)[1].tobytes() + b'\r\n\r\n')
            
    print("[INFO] cleaning up...")
    writer.release()
    vs.release()
    cv2.destroyAllWindows()

@app.route('/video_feed')
def video_feed():
    return Response(process_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed1')
def video_feed1():
    return Response(process_frames1(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed2')
def video_feed2():
    return Response(process_frames2(), mimetype='multipart/x-mixed-replace; boundary=frame')
    
@app.route('/fetch_data')
def fetch_data():
    global letter
    global word
    global sentence
    print(letter)
    data = {'letter': letter, 'word': word, 'sentence':sentence}
    return jsonify(data)

@app.route('/logs')
def view_logs():
    conn = get_db_connection()
    logs = conn.execute('SELECT * FROM logs ORDER BY timestamp DESC').fetchall()
    conn.close()
    return render_template('logs.html', logs=logs)

if __name__ == '__main__':
    initialize_database()
    app.run(debug=True)
