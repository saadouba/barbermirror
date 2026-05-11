# BarberMirror AI

## Concept
BarberMirror AI is an innovative application designed for barber shops, transforming a smart mirror into a live AI symmetry analysis tool. It operates 24/7, displaying the customer's face with real-time symmetry analysis without the need for any buttons or manual input. The system automatically detects a face when a person stands in front of the mirror and provides instant feedback. Crucially, it is designed to work 100% offline, ensuring reliable operation in any environment.

## Features

-   **Live Webcam Feed:** Displays a mirrored view of the customer's face, simulating a real mirror experience.
-   **AI Symmetry Analysis:** Utilizes MediaPipe FaceMesh to analyze facial symmetry.
    -   **Beard Symmetry:** Compares the left and right sides of the jawline, chin, and cheek hair lines.
    -   **Hair Symmetry:** Compares the left and right sides of the hairline, temples, and sideburns.
-   **Symmetry Scores:** Provides separate percentage scores (0-100%) for beard and hair symmetry.
-   **Problem Area Highlighting:** Identifies and highlights specific areas of asymmetry with descriptive text (e.g., "left sideburn lower than right", "chin beard uneven").
-   **Face Detection Indicator:** A green indicator confirms when a face is detected and centered.
-   **Visual Overlays:** Colored lines are drawn on the face to visually represent symmetry differences.
-   **Professional UI:** Features a clean, dark, professional user interface designed to blend seamlessly with a mirror overlay.
-   **Offline Operation:** Functions completely without internet access or cloud services.

## Technical Details

-   **Core Technologies:** Python, MediaPipe FaceMesh, OpenCV.
-   **Landmark Analysis:** Uses MediaPipe face landmarks, specifically focusing on points around the jawline (0-17), temples, and hairline edges for symmetry calculations.

## Target Hardware

This application is optimized for deployment on an **Nvidia Jetson Nano** paired with a USB camera and an HDMI screen. However, it is developed to be initially testable on any computer with a webcam.

## Setup Instructions for Nvidia Jetson Nano

Follow these steps to set up and run the BarberMirror AI application on your Nvidia Jetson Nano.

### 1. Prepare your Jetson Nano

Ensure your Jetson Nano is running the latest JetPack SDK. This includes CUDA, cuDNN, and OpenCV optimized for the Jetson platform. You can flash your SD card with the latest JetPack image from the [Nvidia Developer website](https://developer.nvidia.com/embedded/jetpack).

### 2. Install System Dependencies

Open a terminal on your Jetson Nano and install the necessary system packages:

```bash
sudo apt update
sudo apt install -y python3-pip libopencv-dev
```

### 3. Clone the Repository

Clone the BarberMirror AI repository from GitHub:

```bash
git clone https://github.com/$(gh api user -q .login)/barbermirror.git
cd barbermirror
```

### 4. Install Python Dependencies

Install the required Python libraries using `pip`. It is highly recommended to use a virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Note on MediaPipe:** MediaPipe can be resource-intensive. On the Jetson Nano, ensure you have sufficient swap space and consider running the application with minimal background processes for optimal performance.

### 5. Connect your USB Camera

Connect your USB camera to one of the USB ports on your Jetson Nano. The application is configured to use the default camera (`/dev/video0`). If you have multiple cameras or issues, you might need to adjust the `cv2.VideoCapture(0)` line in `mirror.py` to `cv2.VideoCapture(1)` or another index.

### 6. Run the Application

With your virtual environment activated, run the main application script:

```bash
python3 mirror.py
```

The application window will open, displaying the live camera feed with symmetry analysis. Press `q` to quit the application.

## Project Structure

-   `mirror.py`: The main application script, handling webcam feed, UI rendering, and integration with symmetry analysis.
-   `symmetry.py`: Contains the core logic for calculating beard and hair symmetry using MediaPipe landmarks.
-   `requirements.txt`: Lists all Python dependencies required to run the application.
-   `README.md`: This file, providing project overview and setup instructions.
