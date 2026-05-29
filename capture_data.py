import cv2
import mediapipe as mp
import os
import time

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

def get_eye_crop(frame, landmarks, eye_indices):
    h, w, _ = frame.shape
    x_coords = [int(landmarks[idx].x * w) for idx in eye_indices]
    y_coords = [int(landmarks[idx].y * h) for idx in eye_indices]
    
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    
    padding = 10
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w, x_max + padding)
    y_max = min(h, y_max + padding)
    
    crop = frame[y_min:y_max, x_min:x_max]
    return crop

def main():
    import shutil
    
    print("Clearing old dataset images...")
    if os.path.exists('dataset/open'):
        shutil.rmtree('dataset/open')
    if os.path.exists('dataset/closed'):
        shutil.rmtree('dataset/closed')
        
    # Create dataset directories
    os.makedirs('dataset/open', exist_ok=True)
    os.makedirs('dataset/closed', exist_ok=True)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("\n--- DATASET CAPTURE ---")
    print("We will capture 200 images of your eyes OPEN, and then 200 images CLOSED.")
    input("Press ENTER when you are ready to start with eyes OPEN...")
    
    capture_count = 0
    target_count = 200
    state = "open"
    
    print("\nCapturing OPEN eyes. Blink normally, but keep them mostly open.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        display_frame = frame.copy()
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            left_eye_crop = get_eye_crop(frame, landmarks, LEFT_EYE)
            right_eye_crop = get_eye_crop(frame, landmarks, RIGHT_EYE)
            
            if left_eye_crop.size > 0 and right_eye_crop.size > 0:
                # Save the crops
                timestamp = int(time.time() * 1000)
                cv2.imwrite(f"dataset/{state}/left_{timestamp}.jpg", left_eye_crop)
                cv2.imwrite(f"dataset/{state}/right_{timestamp}.jpg", right_eye_crop)
                
                capture_count += 1
                
        # UI
        cv2.putText(display_frame, f"Capturing: {state.upper()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Count: {capture_count}/{target_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        cv2.imshow('Data Capture', display_frame)
        cv2.waitKey(1)
        
        if capture_count >= target_count:
            if state == "open":
                print("\nDONE capturing OPEN eyes!")
                # Play a sound to alert user
                os.system('afplay /System/Library/Sounds/Glass.aiff &')
                
                input("Now, close your eyes and ask a friend to press ENTER, or position your fingers on the ENTER key, close your eyes, and press it...")
                
                state = "closed"
                capture_count = 0
                print("Capturing CLOSED eyes in 3 seconds... Keep them closed!")
                time.sleep(3)
            else:
                print("\nDONE capturing CLOSED eyes!")
                os.system('afplay /System/Library/Sounds/Glass.aiff &')
                break

    cap.release()
    cv2.destroyAllWindows()
    
    print("\nDataset capture complete!")
    print("You can now run: python3 train.py")

if __name__ == "__main__":
    main()
