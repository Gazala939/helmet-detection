import cv2
from ultralytics import YOLO
import easyocr

# Load YOLO model
model = YOLO("yolov8n.pt")

# Load OCR reader
reader = easyocr.Reader(['en'])

# Open video
cap = cv2.VideoCapture("input/input_video.mp4")

# Get video width & height
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

# Video writer (IMPORTANT FIX)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output/output_video.avi', fourcc, 20.0, (frame_width, frame_height))

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    # Run YOLO detection
    results = model(frame)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # =========================
            # 🚫 HELMET DETECTION LOGIC
            # =========================
            if label == "person":
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
                cv2.putText(frame, "No Helmet", (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            # =========================
            # 🚗 NUMBER PLATE LOGIC
            # =========================
            if label == "motorcycle":
                cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
                cv2.putText(frame, "Bike", (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

                # Crop bottom part (plate area)
                plate_img = frame[int(y2-100):y2, x1:x2]

                if plate_img.size > 0:

                    # Preprocessing
                    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
                    gray = cv2.bilateralFilter(gray, 11, 17, 17)
                    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

                    # OCR
                    result = reader.readtext(thresh)

                    for res in result:
                        text = res[1]

                        # Filter small garbage text
                        if len(text) > 5:
                            print("Detected Plate:", text)

                            cv2.putText(frame, text, (x1, y2+25),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # Show video
    cv2.imshow("Helmet & Plate Detection", frame)

    # Save video
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release everything
cap.release()
out.release()
cv2.destroyAllWindows()