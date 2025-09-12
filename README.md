# ARG_8000
Autonomous grape-picking robot built with Raspberry Pi, stereo vision, and YOLO-based grape detection

## Model Weights
Model weights can be found here: https://drive.google.com/file/d/1wz0pACVMTV9x1HwatQSxKj8wSWG5yOcQ/view?usp=sharing

[![Roboflow Dataset Download](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/aadi-umrani-lymyq/grapedetect2)

## Getting Started
To perform object detection, run the `grapes_yolov3.py` file.

## Description
This project implements a real-time grape detection system using YOLOv3. The system can detect grapes in video streams and estimate yield based on the detected count.

### Features
- Real-time grape detection using YOLOv3
- Arduino-based servo control for camera movement
- Yield estimation based on grape count
- Support for multiple camera inputs
- Integration with Roboflow for model training

### System Requirements
- Python 3.6+
- OpenCV
- NumPy
- PySerial (for Arduino communication)
- YOLOv3 weights and configuration

### Usage
1. Connect your camera and Arduino (if using servo control)
2. Run `python yolov3img.py` for the full application
3. Press 'q' to quit the application

### Project Structure
- `yolov3img.py` - Main application with camera and servo control
- `grapes_yolov3.py` - Grape detection implementation
- `arduino_servo_control/` - Arduino code for servo control
- `yolov3.cfg` - YOLO model configuration
- `yv3_grapes.weights` - Pre-trained model weights

### License
This project is licensed under the MIT License - see the LICENSE file for details.
