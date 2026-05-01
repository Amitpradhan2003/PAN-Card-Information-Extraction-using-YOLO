
### For photo

from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")
# Test image
image_path = r"C:\Users\ap505\Downloads\pan.jpg"

results = model(image_path)


# Show results
for result in results:
    frame = result.plot()

    cv2.imshow("Detection", frame)
    cv2.waitKey(0)

cv2.destroyAllWindows()



### For video detection

# from ultralytics import YOLO
# import cv2

# model = YOLO("runs/detect/train/weights/best.pt")
# cap = cv2.VideoCapture(0)

# while True:
#     ret, frame = cap.read()

#     results = model(frame)

#     annotated_frame = results[0].plot()

#     cv2.imshow("PAN Card Detection", annotated_frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()