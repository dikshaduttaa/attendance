import cv2
import os

person_name = input("Enter name of person to register: ").strip()
save_path = f'dataset/{person_name}'
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0
min_required = 5
max_images = 50

print(f"[INFO] Capturing images for {person_name}... (Press 'q' to stop after {min_required} images)")

while count < max_images:
    ret, frame = cap.read()
    if not ret:
        break

    face = cv2.resize(frame, (224, 224))
    filename = os.path.join(save_path, f"{count}.jpg")
    cv2.imwrite(filename, face)
    count += 1

    cv2.putText(frame, f"{count}/{max_images}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Collecting Faces", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') and count >= min_required:
        print(f"[INFO] Stopped at {count} images (user quit).")
        break

cap.release()
cv2.destroyAllWindows()
print(f"[INFO] Collected {count} images for {person_name}. You can now retrain the model.")
