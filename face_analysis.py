import cv2
import mediapipe as mp
from deepface import DeepFace
from feat import Detector
from collections import deque
import pyttsx3
import time

# --- Voice Engine Setup ---
engine = pyttsx3.init()
engine.setProperty("rate", 170)
engine.setProperty("volume", 1.0)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# --- MediaPipe Setup ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# --- Feat Detector ---
detector = Detector(au_model="svm", emotion_model="resmasknet")

# --- Video Capture ---
cap = cv2.VideoCapture(0)
print("Camera started. Press 'q' to exit.")

# --- Stabilization Buffer (20 frames) ---
BUFFER_SIZE = 20
emotion_buffer = deque(maxlen=BUFFER_SIZE)

# --- Freeze mechanism ---
freeze_emotion = "N/A"
freeze_expiry = 0

last_speak_time = 0
speak_interval = 3   # seconds

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_detected = False
    emotion = "N/A"
    confidence = 0
    blink_status = "N/A"

    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        face_detected = True

        # --- DeepFace se Emotion Detection ---
        try:
            analysis = DeepFace.analyze(rgb_frame, actions=['emotion'], enforce_detection=False)
            dominant = analysis[0]['dominant_emotion']
            confidence = round(analysis[0]['emotion'][dominant], 2)
            emotion_buffer.append(dominant)

            # Stable emotion from buffer
            detected_emotion = max(set(emotion_buffer), key=emotion_buffer.count)

            # Agar freeze expire ho gaya hai → naya emotion set karo
            if time.time() > freeze_expiry:
                freeze_emotion = detected_emotion

                # Adaptive freeze duration
                if confidence > 80:
                    freeze_expiry = time.time() + 3  # 3 sec
                elif confidence > 50:
                    freeze_expiry = time.time() + 5  # 5 sec
                else:
                    freeze_expiry = time.time() + 7  # 7 sec

        except Exception:
            detected_emotion = "Unknown"
            confidence = 0
    else:
        face_detected = False
        detected_emotion = "No Face"
        confidence = 0
        freeze_emotion = "No Face"

    # Final emotion to display = freeze_emotion
    emotion = freeze_emotion

    # --- Eye Blink Detection ---
    if results.multi_face_landmarks:
        for landmarks in results.multi_face_landmarks:
            left_eye = landmarks.landmark[159].y - landmarks.landmark[145].y
            right_eye = landmarks.landmark[386].y - landmarks.landmark[374].y
            if left_eye < 0.01 and right_eye < 0.01:
                blink_status = "Blink"
            else:
                blink_status = "Open"
    else:
        blink_status = "No Face"

    # --- Text Overlay ---
    cv2.putText(frame, f"Emotion: {emotion}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Confidence: {confidence}%", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.putText(frame, f"Eye: {blink_status}", (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Freeze timer display
    remaining = round(freeze_expiry - time.time(), 1)
    if remaining > 0:
        cv2.putText(frame, f"Freeze: {remaining}s", (30, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

    if not face_detected:
        cv2.putText(frame, "No Face Detected", (30, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Face Analysis", frame)

    # --- Voice Feedback ---
    current_time = time.time()
    if current_time - last_speak_time > speak_interval:
        if not face_detected:
            speak("No face detected")
        else:
            speak(f"You look {emotion}")
        last_speak_time = current_time

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
