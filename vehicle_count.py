import cv2
import numpy as np

# Load video
cap = cv2.VideoCapture('video.mp4')

# Line position for counting
count_line_position = 550

# Background subtractor
algo = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)

vehicle_count = 0
detections = []  # store center points

# Function to check if vehicle already counted
def center_in_line(y, line_y):
    return line_y - 10 < y < line_y + 10

while True:
    ret, frame = cap.read() 
    if not ret:
        break

    # Preprocessing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 5)

    # Background subtraction
    mask = algo.apply(blur)

    # Morphological operations
    dilated = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closing = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(closing, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Draw counting line
    cv2.line(frame, (0, count_line_position), (frame.shape[1], count_line_position), (256, 127, 0), 3)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:  # filter small objects
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            # Vehicle center point
            cx = int(x + w/2)
            cy = int(y + h/2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # Count vehicle if it crosses the line
            if center_in_line(cy, count_line_position):
                if (cx, cy) not in detections:  # avoid double counting
                    detections.append((cx, cy))
                    vehicle_count += 1

    # Display count
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Vehicle Detection", frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
