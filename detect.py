import cv2
import mediapipe as mp
import numpy as np
import torch
import os
import time
from torchvision import transforms
from PIL import Image
from model import EyeClassifier

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# MediaPipe landmark indices for left and right eyes
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# Load PyTorch model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = EyeClassifier().to(device)
MODEL_PATH = 'eye_model.pth'

model_loaded = False
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    model_loaded = True
    print("Model loaded successfully.")
else:
    print(f"Warning: {MODEL_PATH} not found. Running in mock mode (will randomly guess).")

transform = transforms.Compose([
    transforms.Resize((24, 24)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def get_eye_crop(frame, landmarks, eye_indices):
    h, w, _ = frame.shape
    x_coords = [int(landmarks[idx].x * w) for idx in eye_indices]
    y_coords = [int(landmarks[idx].y * h) for idx in eye_indices]
    
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    
    # Add some padding
    padding = 10
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w, x_max + padding)
    y_max = min(h, y_max + padding)
    
    crop = frame[y_min:y_max, x_min:x_max]
    return crop, (x_min, y_min, x_max, y_max)

def predict_eye_state(eye_crop):
    if not model_loaded:
        # Mock mode: Return random open/closed if model not trained
        return 1 if np.random.rand() > 0.5 else 0

    if eye_crop.size == 0 or eye_crop.shape[0] == 0 or eye_crop.shape[1] == 0:
        return 1 # Assume open if unable to crop

    # Convert BGR to Grayscale using OpenCV
    gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY)
    pil_img = Image.fromarray(gray)
    input_tensor = transform(pil_img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()
    
    # 1 is Open, 0 is Closed
    return 1 if prob > 0.5 else 0

def play_alarm():
    # Play system beep on Mac asynchronously
    os.system('afplay /System/Library/Sounds/Ping.aiff &')

def main():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam. Make sure your camera is connected and permissions are granted.")
        return
        
    CLOSED_FRAMES_THRESHOLD = 15 # Number of consecutive frames eyes closed to trigger alarm
    closed_frames_count = 0
    alarm_on = False
    last_alarm_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from webcam. Your Mac might require you to completely restart this editor/terminal after granting camera permissions.")
            break
            
        # Flip the image horizontally for a later selfie-view display
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = face_mesh.process(rgb_frame)
        
        state_text = "Eyes: Not Detected"
        color = (0, 255, 255)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            # Extract left and right eye crops
            left_eye_crop, left_bbox = get_eye_crop(frame, landmarks, LEFT_EYE)
            right_eye_crop, right_bbox = get_eye_crop(frame, landmarks, RIGHT_EYE)
            
            if left_eye_crop.size > 0 and right_eye_crop.size > 0:
                # Draw bounding boxes
                cv2.rectangle(frame, (left_bbox[0], left_bbox[1]), (left_bbox[2], left_bbox[3]), (255, 0, 0), 2)
                cv2.rectangle(frame, (right_bbox[0], right_bbox[1]), (right_bbox[2], right_bbox[3]), (255, 0, 0), 2)
                
                # Predict
                left_state = predict_eye_state(left_eye_crop)
                right_state = predict_eye_state(right_eye_crop)
                
                if left_state == 0 and right_state == 0:
                    state_text = "Eyes: CLOSED"
                    color = (0, 0, 255)
                    closed_frames_count += 1
                else:
                    state_text = "Eyes: OPEN"
                    color = (0, 255, 0)
                    closed_frames_count = 0
                    alarm_on = False
                    
                if closed_frames_count >= CLOSED_FRAMES_THRESHOLD:
                    cv2.putText(frame, "DROWSINESS DETECTED!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                    current_time = time.time()
                    if not alarm_on or (current_time - last_alarm_time > 1.0):
                        play_alarm()
                        alarm_on = True
                        last_alarm_time = current_time
                        
        # Display Status
        cv2.putText(frame, state_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Closed Frames: {closed_frames_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        if not model_loaded:
            cv2.putText(frame, "MOCK MODE (Model not found)", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
        cv2.imshow('Driver Drowsiness Detection', frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
