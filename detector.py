import cv2
import numpy as np

# --- SETTINGS ---
CONF_THRESHOLD = 0.5  # Confidence threshold
NMS_THRESHOLD = 0.4   # Non-maximum suppression threshold
INPUT_WIDTH = 416     # Width of input image
INPUT_HEIGHT = 416    # Height of input image

# --- LOAD THE MODEL ---
# Load class names
classes = []
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# Load the neural network
net = cv2.dnn.readNet("yolov3-tiny.weights", "yolov3-tiny.cfg")
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# Get the names of the output layers
layer_names = net.getLayerNames()
try:
    # Handle variations in OpenCV versions
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
except:
    output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]

# --- HELPER FUNCTION TO DRAW BOXES ---
def draw_prediction(img, class_id, confidence, x, y, x_plus_w, y_plus_h):
    """Draws the bounding box and label on the image."""
    label = str(classes[class_id])
    color = (0, 255, 0)  # Green
    
    # Draw the bounding box
    cv2.rectangle(img, (x, y), (x_plus_w, y_plus_h), color, 2)
    
    # Draw the label text
    text = f"{label}: {confidence:.2f}"
    cv2.putText(img, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

# --- INITIALIZE WEBCAM ---
# 0 is the default webcam. Change to a video file path to use a video.
cap = cv2.VideoCapture(0)

print("Starting webcam... Press 'q' to quit.")

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Get the frame dimensions
    (frame_height, frame_width) = frame.shape[:2]

    # --- 1. PREPARE THE FRAME FOR THE MODEL ---
    # Create a "blob" from the image.
    # This formats the image (scales, resizes) to fit the network's input requirements.
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (INPUT_WIDTH, INPUT_HEIGHT), swapRB=True, crop=False)

    # --- 2. RUN THE MODEL (FORWARD PASS) ---
    net.setInput(blob)
    outputs = net.forward(output_layers)

    # --- 3. PROCESS THE DETECTIONS ---
    boxes = []
    confidences = []
    class_ids = []

    # Loop over each of the network's outputs
    for out in outputs:
        # Loop over each detection in that output
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            # Filter out weak predictions
            if confidence > CONF_THRESHOLD:
                # Get the coordinates of the bounding box
                center_x = int(detection[0] * frame_width)
                center_y = int(detection[1] * frame_height)
                w = int(detection[2] * frame_width)
                h = int(detection[3] * frame_height)
                
                # Calculate top-left corner
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                # Store the detection
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # --- 4. APPLY NON-MAXIMUM SUPPRESSION (NMS) ---
    # This removes redundant, overlapping boxes for the same object
    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)

    # --- 5. DRAW THE FINAL BOXES ---
    if len(indices) > 0:
        for i in indices.flatten():
            (x, y) = (boxes[i][0], boxes[i][1])
            (w, h) = (boxes[i][2], boxes[i][3])
            
            draw_prediction(frame, class_ids[i], confidences[i], x, y, x + w, y + h)

    # --- 6. DISPLAY THE RESULT ---
    cv2.imshow("Smart Object Detection", frame)
    
    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- CLEAN UP ---
cap.release()
cv2.destroyAllWindows()

