import cv2
import numpy as np
import dlib
from imutils import face_utils
from scipy.spatial import distance as dist
import pyttsx3
import threading
import tkinter as tk
from PIL import Image, ImageTk
import os

# Text-to-Speech setup
engine = pyttsx3.init()

def speak_alert_once(app_ref):
    if app_ref.ALERT_RUNNING:
        engine.say("Wake up, you are drowsy")
        engine.runAndWait()
        app_ref.ALERT_RUNNING = False

def speak_sunglasses(app_ref):
    if app_ref.SUNGLASSES_ALERTED:
        engine.say("Please remove the sunglasses")
        engine.runAndWait()
        app_ref.SUNGLASSES_ALERTED = False

# EAR calculation
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# GUI class
class DrowsinessApp:
    def __init__(self, master):
        self.master = master
        master.title("Driver Drowsiness Detector")
        master.geometry("800x600")
        master.configure(bg="#222")

        self.label = tk.Label(master, bg="#222")
        self.label.pack()

        self.status_text = tk.StringVar()
        self.status_label = tk.Label(master, textvariable=self.status_text, font=("Arial", 20), bg="#222", fg="white")
        self.status_label.pack(pady=10)

        self.start_button = tk.Button(master, text="Start", command=self.start_detection, font=("Arial", 14), width=10)
        self.start_button.pack(pady=5)

        self.stop_button = tk.Button(master, text="Stop", command=self.stop_detection, font=("Arial", 14), width=10, state="disabled")
        self.stop_button.pack(pady=5)

        self.master.protocol("WM_DELETE_WINDOW", self.on_close)

        self.running = False
        self.cap = None
        self.COUNTER = 0
        self.ALERT_RUNNING = False
        self.SUNGLASSES_ALERTED = False

        self.EYE_AR_THRESH = 0.25
        self.EYE_AR_CONSEC_FRAMES = 20

        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        (self.lStart, self.lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        (self.rStart, self.rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    def start_detection(self):
        self.cap = cv2.VideoCapture(0)
        self.running = True
        self.COUNTER = 0
        self.ALERT_RUNNING = False
        self.SUNGLASSES_ALERTED = False
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.detect()

    def stop_detection(self):
        self.running = False
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        if self.cap:
            self.cap.release()
        self.label.config(image="")
        self.status_text.set("Stopped")
        self.ALERT_RUNNING = False
        self.SUNGLASSES_ALERTED = False

    def on_close(self):
        self.stop_detection()
        self.master.destroy()

    def detect(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)

        status = "ACTIVE"
        color = (0, 255, 0)
        sunglasses_detected = False

        if len(rects) == 0:
            self.status_text.set("No Face Detected")
        else:
            for rect in rects:
                try:
                    shape = self.predictor(gray, rect)
                    shape = face_utils.shape_to_np(shape)

                    leftEye = shape[self.lStart:self.lEnd]
                    rightEye = shape[self.rStart:self.rEnd]
                    leftEAR = eye_aspect_ratio(leftEye)
                    rightEAR = eye_aspect_ratio(rightEye)
                    ear = (leftEAR + rightEAR) / 2.0

                    cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 255), 1)
                    cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 255), 1)

                    if ear < self.EYE_AR_THRESH:
                        self.COUNTER += 1
                        if self.COUNTER >= self.EYE_AR_CONSEC_FRAMES:
                            status = "DROWSY!"
                            color = (0, 0, 255)
                            if not self.ALERT_RUNNING:
                                self.ALERT_RUNNING = True
                                threading.Thread(target=speak_alert_once, args=(self,), daemon=True).start()
                    else:
                        self.COUNTER = 0
                        if self.ALERT_RUNNING:
                            self.ALERT_RUNNING = False
                        status = "ACTIVE"
                        color = (0, 255, 0)
                        self.SUNGLASSES_ALERTED = False

                except Exception as e:
                    sunglasses_detected = True
                    status = "Please remove sunglasses"
                    color = (0, 140, 255)
                    if not self.SUNGLASSES_ALERTED:
                        self.SUNGLASSES_ALERTED = True
                        threading.Thread(target=speak_sunglasses, args=(self,), daemon=True).start()

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        self.status_text.set(status)

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        imgtk = ImageTk.PhotoImage(image=img)
        self.label.imgtk = imgtk
        self.label.configure(image=imgtk)

        if self.running:
            self.master.after(30, self.detect)  # reduced CPU usage

# Start GUI
if __name__ == "__main__":
    if not os.path.exists("shape_predictor_68_face_landmarks.dat"):
        print("❌ Missing: shape_predictor_68_face_landmarks.dat")
        print("👉 Download it from:")
        print("   https://github.com/AKSHAYUBHAT/TensorFace/blob/master/openface/models/dlib/shape_predictor_68_face_landmarks.dat?raw=true")
        exit()

    root = tk.Tk()
    app = DrowsinessApp(root)
    root.mainloop()
