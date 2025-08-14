import cv2
import numpy as np
import torch
import pandas as pd
from sort import Sort
import time
from datetime import datetime

# --------------------------
# 1. LOAD LOCAL VIDEO (downloaded as input.mp4)
# --------------------------
cap = cv2.VideoCapture("input.f625.mp4")
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('annotated_output.mp4', fourcc, 20.0, (frame_width, frame_height))

# --------------------------
# 2. LOAD YOLOv5 MODEL
# --------------------------
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
model.classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# --------------------------
# 3. SETUP TRACKER (SORT)
# --------------------------
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

# --------------------------
# 4. DEFINE LANES (adjust coordinates to match video)
# --------------------------
lanes = [
    ((0, 0), (400, 720)),    # Lane 1 - left
    ((400, 0), (800, 720)),  # Lane 2 - middle
    ((800, 0), (1280, 720))  # Lane 3 - right
]

# --------------------------
# 5. DATA STORAGE
# --------------------------
vehicle_data = []
lane_counts = {1: 0, 2: 0, 3: 0}
seen_ids = set()

# --------------------------
# 6. PROCESS VIDEO
# --------------------------
frame_num = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    results = model(frame)
    detections = []
    
    # Lower detection threshold to 0.2 for more catches
    for *xyxy, conf, cls in results.xyxy[0]:
        x1, y1, x2, y2 = map(int, xyxy)
        if int(cls) in [2, 3, 5, 7] and float(conf) > 0.2:
            detections.append([x1, y1, x2, y2, float(conf)])
    
    # 🟢 Debug print - check how many objects YOLO detects
    print(f"Frame {frame_num}: Detected {len(detections)} objects")

    tracked_objects = tracker.update(np.array(detections))

    for obj in tracked_objects:
        x1, y1, x2, y2, obj_id = map(int, obj)
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # Determine lane
        lane_id = None
        for idx, (p1, p2) in enumerate(lanes, start=1):
            if p1[0] <= cx <= p2[0]:
                lane_id = idx
                break
        
        if lane_id is not None and obj_id not in seen_ids:
            lane_counts[lane_id] += 1
            seen_ids.add(obj_id)
            vehicle_data.append({
                "Vehicle_ID": obj_id,
                "Lane": lane_id,
                "Frame": frame_num,
                "Timestamp": datetime.now().strftime("%H:%M:%S")
            })
        
        # Draw bounding box & info
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"ID {obj_id} L{lane_id}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Draw lane lines
    for idx, (p1, p2) in enumerate(lanes, start=1):
        cv2.line(frame, p1, p2, (255, 0, 0), 2)
        cv2.putText(frame, f"Lane {idx}: {lane_counts[idx]}", (p1[0] + 20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Traffic Flow Analysis", frame)
    if cv2.waitKey(1) == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()

# --------------------------
# 7. SAVE CSV
# --------------------------
df = pd.DataFrame(vehicle_data)
df.to_csv("traffic_counts.csv", index=False)

# --------------------------
# 8. PRINT SUMMARY
# --------------------------
print("\nFinal Vehicle Counts per Lane:")
for lane_id, count in lane_counts.items():
    print(f"Lane {lane_id}: {count}")
