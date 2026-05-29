# Driver Drowsiness Detection

A real-time driver drowsiness detection system built with **MediaPipe**, **OpenCV**, and **PyTorch**.

## Features
- Real-time face and eye landmark detection using MediaPipe Face Mesh.
- Convolutional Neural Network (CNN) built in PyTorch to classify eye crops as Open or Closed.
- Audible alert triggers when eyes remain closed for a consecutive number of frames.

## Setup

1. **Install Dependencies:**
   Ensure you have Python installed, then install the required packages:
   ```bash
   pip3 install -r requirements.txt
   ```
   *(If `pip3` doesn't work, try `python3 -m pip install -r requirements.txt`)*

2. **Prepare Dataset & Train Model:**
   To train the CNN model, you will need a dataset like the [MRL Eye Dataset](http://mrl.cs.vsb.cz/eyedataset).
   - Create a directory named `dataset/` in this folder.
   - Inside `dataset/`, create two folders: `open/` and `closed/`.
   - Place your cropped eye images into the respective folders.
   - Run the training script:
     ```bash
     python3 train.py
     ```
   This will train the PyTorch model and save it as `eye_model.pth` in the project root.

3. **Run Real-Time Detection:**
   Ensure your webcam is connected and run the following command:
   ```bash
   python3 detect.py
   ```
   *Note: If `eye_model.pth` is not found, the script will run in a mock mode with random predictions. This allows you to test the UI, webcam, and MediaPipe landmark detection even without a trained model.*

## How it Works
1. **OpenCV** captures frames from the webcam.
2. **MediaPipe Face Mesh** locates the precise 3D landmarks for the face and specifically the left and right eyes.
3. The eye regions are cropped based on the landmarks.
4. The cropped eye images are resized to 24x24 pixels, converted to grayscale, and normalized.
5. The **PyTorch CNN** takes these preprocessed crops and predicts whether the eye is open or closed.
6. If both eyes are detected as "closed" for over 15 consecutive frames, an audible alert is played using the macOS system bell (`afplay`), and a warning is displayed on the screen.
