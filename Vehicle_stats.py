from ultralytics import YOLO
import cv2
import pandas as pd

VIDEO_PATH = r"C:\Users\HP\PycharmProjects\PythonProject2\videos\sample_video.mp4"

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(VIDEO_PATH)

# Get video information
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

duration_seconds = frame_count / fps
duration_minutes = duration_seconds / 60

print(f"Video Duration: {duration_minutes:.2f} minutes")

# Counting line position
line_y = 300

counted_ids = set()

# Vehicle counters
car_count = 0
bike_count = 0
bus_count = 0
truck_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml"
    )

    # Draw counting line
    cv2.line(
        frame,
        (0, line_y),
        (frame.shape[1], line_y),
        (255, 0, 0),
        3
    )

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        for box, track_id, cls in zip(boxes, ids, classes):

            x1, y1, x2, y2 = map(int, box)

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            class_name = model.names[int(cls)]

            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            if cy > line_y and track_id not in counted_ids:

                counted_ids.add(track_id)

                if class_name == "car":
                    car_count += 1

                elif class_name == "motorcycle":
                    bike_count += 1

                elif class_name == "bus":
                    bus_count += 1

                elif class_name == "truck":
                    truck_count += 1

    total_live = car_count + bike_count + bus_count + truck_count

    # Display live stats
    cv2.putText(frame, f"Cars: {car_count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Motorcycles: {bike_count}",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Buses: {bus_count}",
                (20, 120), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Trucks: {truck_count}",
                (20, 160), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Total: {total_live}",
                (20, 200), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2)

    cv2.imshow("Traffic Analysis", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# Final statistics
total = car_count + bike_count + bus_count + truck_count

vehicles_per_minute = total / duration_minutes

# Traffic classification
if vehicles_per_minute < 20:
    traffic_status = "Low Traffic"
elif vehicles_per_minute < 50:
    traffic_status = "Moderate Traffic"
else:
    traffic_status = "Heavy Traffic"

print("\nTraffic Analysis Report")
print("----------------------")
print("Cars:", car_count)
print("Motorcycles:", bike_count)
print("Buses:", bus_count)
print("Trucks:", truck_count)
print("Total Vehicles:", total)
print("Vehicles Per Minute:", round(vehicles_per_minute, 2))
print("Traffic Status:", traffic_status)

# Save report
df = pd.DataFrame({
    "Cars": [car_count],
    "Motorcycles": [bike_count],
    "Buses": [bus_count],
    "Trucks": [truck_count],
    "Total_Vehicles": [total],
    "Vehicles_Per_Minute": [round(vehicles_per_minute, 2)],
    "Traffic_Status": [traffic_status]
})

df.to_csv("traffic_report.csv", index=False)

print("Report saved successfully!")