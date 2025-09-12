import cv2
import numpy as np
import time
import serial
import serial.tools.list_ports
from math import atan2, degrees

class ArduinoServoControl:
    def __init__(self, port=None, baudrate=9600):
        self.serial_connection = None
        self.port = port
        self.baudrate = baudrate
        self.current_pan = 90  # Center position (0-180)
        self.current_tilt = 90  # Center position (0-180)
        self.connect()
    
    def connect(self):
        """Try to connect to Arduino"""
        if self.port is None:
            # Try to find Arduino port automatically
            ports = list(serial.tools.list_ports.comports())
            for p in ports:
                if 'Arduino' in p.description or 'CH340' in p.description or 'USB' in p.description:
                    self.port = p.device
                    break
        
        if self.port:
            try:
                self.serial_connection = serial.Serial(self.port, self.baudrate, timeout=1)
                time.sleep(2)  # Wait for Arduino to reset
                print(f"Connected to Arduino on {self.port}")
                return True
            except Exception as e:
                print(f"Failed to connect to Arduino: {e}")
                return False
        else:
            print("Arduino not found. Running in simulation mode.")
            return False
    
    def move_servo(self, pan=None, tilt=None):
        """Send servo position to Arduino"""
        if pan is not None:
            self.current_pan = max(0, min(180, int(pan)))
        if tilt is not None:
            self.current_tilt = max(0, min(180, int(tilt)))
            
        if self.serial_connection and self.serial_connection.is_open:
            try:
                command = f"{self.current_pan},{self.current_tilt}\n"
                self.serial_connection.write(command.encode())
                return True
            except Exception as e:
                print(f"Error sending command to Arduino: {e}")
                return False
        return False

# Initialize Arduino in simulation mode
print("Running in simulation mode (Arduino not required)")
arduino = ArduinoServoControl(port=None)  # Will run in simulation mode

# Load the YOLO v3 network with optimizations
print("Loading YOLO model with optimizations...")
net = cv2.dnn.readNetFromDarknet('yolov3.cfg', 'yv3_grapes.weights')

# Try to use OpenCL acceleration if available
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# Enable OpenVINO for better CPU performance (if available)
try:
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE)
    print("Using OpenVINO backend for better performance")
except:
    print("Using default CPU backend")

# Load the classes
with open('obj.names', 'r') as f:
    classes = [line.strip() for line in f.readlines()]

# Initialize the webcam
def find_available_cameras(max_tested=3):
    """Find all available cameras and return a list of working camera indices."""
    available_cameras = []
    for i in range(max_tested):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            # Test if we can actually read a frame (some cameras might be in use)
            ret = cap.grab()
            if ret:
                available_cameras.append(i)
            cap.release()
    return available_cameras

print("Searching for available cameras...")
available_cameras = find_available_cameras()

if not available_cameras:
    print("Error: No cameras found!")
    exit()

print(f"Available cameras: {available_cameras}")
# Use the last found camera (usually the USB camera)
camera_index = available_cameras[-1]
print(f"Using camera at index {camera_index}")

# Initialize the selected camera
cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

# Set camera resolution for better performance (lower resolution = higher FPS)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # Lower resolution for better FPS
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)  # Try to set FPS (may be limited by camera)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))  # Use MJPG codec for better performance

# Check if camera opened successfully
if not cap.isOpened():
    print(f"Error: Could not open camera at index {camera_index}.")
    exit()

# Print camera info
print(f"Camera {camera_index} opened successfully")

print("Camera started. Press 'q' to quit.")

# For FPS calculation
prev_time = time.time()

try:
    while True:
        # Calculate FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time
        
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        # Create a smaller blob for faster processing (trade-off between speed and accuracy)
        blob = cv2.dnn.blobFromImage(
            frame, 
            scalefactor=1/255.0, 
            size=(224, 224),  # Smaller size for faster processing
            swapRB=True, 
            crop=False
        )
        
        # Set the input blob for the network
        net.setInput(blob)
        
        # Forward pass through the network
        outs = net.forward(net.getUnconnectedOutLayersNames())
        
        # Process the outputs
        class_ids = []
        confidences = []
        boxes = []
        centers = []  # To store centers of detected grapes
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
        
                # Higher confidence threshold to reduce false positives and processing
                if confidence > 0.6:  # Increased from 0.5 to 0.6 for better performance
                    # Object detected
                    center_x = int(detection[0] * frame.shape[1])
                    center_y = int(detection[1] * frame.shape[0])
                    w = int(detection[2] * frame.shape[1])
                    h = int(detection[3] * frame.shape[0])
        
                    # Rectangle coordinates
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    # Ensure the bounding box is within the frame
                    x, y, w, h = max(0, x), max(0, y), w, h
                    if x + w > frame.shape[1]:
                        w = frame.shape[1] - x
                    if y + h > frame.shape[0]:
                        h = frame.shape[0] - y
        
                    center_x = x + w//2
                    center_y = y + h//2
                    boxes.append([x, y, w, h])
                    centers.append((center_x, center_y))
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply non-maximum suppression
        if len(boxes) > 0:
            indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        else:
            indexes = []
        
        # Draw bounding boxes and labels
        for i in range(len(boxes)):
            if i in indexes:
                x, y, w, h = boxes[i]
                label = str(classes[class_ids[i]])
                confidence = confidences[i]
                color = (0, 255, 0)  # Green color for bounding box
                
                # Draw rectangle and label
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f'{label} {confidence:.2f}', (x, y - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Display FPS and performance info
        fps_text = f'FPS: {fps:.1f} | Resolution: {frame.shape[1]}x{frame.shape[0]}'
        cv2.putText(frame, fps_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Center the camera on the largest grape
        if len(boxes) > 0 and len(indexes) > 0:
            # Find the largest grape (by area)
            max_area = 0
            largest_idx = 0
            for i in range(len(boxes)):
                if i in indexes:
                    x, y, w, h = boxes[i]
                    area = w * h
                    if area > max_area:
                        max_area = area
                        largest_idx = i
            
            # Get center of the largest grape
            center_x, center_y = centers[largest_idx]
            
            # Draw center point
            cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
            
            # Calculate frame center
            frame_center_x = frame.shape[1] // 2
            frame_center_y = frame.shape[0] // 2
            
            # Draw frame center
            cv2.circle(frame, (frame_center_x, frame_center_y), 5, (255, 0, 0), -1)
            
            # Calculate offset from center
            offset_x = center_x - frame_center_x
            offset_y = center_y - frame_center_y
            
            # Calculate new servo positions (simple P controller)
            pan_speed = 1  # Adjust sensitivity
            tilt_speed = 1  # Adjust sensitivity
            
            new_pan = arduino.current_pan - (offset_x / frame_center_x) * 20 * pan_speed
            new_tilt = arduino.current_tilt + (offset_y / frame_center_y) * 20 * tilt_speed
            
            # Move servos
            arduino.move_servo(pan=new_pan, tilt=new_tilt)
            
            # Display offset info
            cv2.putText(frame, f'Offset: {offset_x:.0f}, {offset_y:.0f}', (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Display processing time
        processing_time = (time.time() - current_time) * 1000  # in ms
        cv2.putText(frame, f'Process: {processing_time:.1f}ms', (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Display the resulting frame
        cv2.imshow('Grape Detection - Press Q to quit', frame)
        
        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
except Exception as e:
    print(f"An error occurred: {e}")
    
finally:
    # Release the webcam and close all windows
    cap.release()
    cv2.destroyAllWindows()

# Release the webcam and close all windows
cap.release()
cv2.destroyAllWindows()