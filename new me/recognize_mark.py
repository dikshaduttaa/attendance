import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
VALIDATION_SPLIT = 0.2
RECOGNITION_FRAMES = 5

def retrain_model():
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=VALIDATION_SPLIT
    )

    train_data = datagen.flow_from_directory(
        'dataset',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    val_data = datagen.flow_from_directory(
        'dataset',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )

    model = load_model('models/face_model.h5')
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[early_stopping]
    )

    model.save('models/face_model.h5')
    plot_accuracy_graph(history)

import matplotlib.pyplot as plt

def plot_accuracy_graph(history):
    if not history or 'accuracy' not in history.history or 'val_accuracy' not in history.history:
        return

    show_plot = input("Do you want to see the training accuracy graph? (y/n): ").strip().lower()
    if show_plot == 'y':
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        epochs_range = range(1, len(acc) + 1)

        plt.figure(figsize=(8, 6))
        plt.plot(epochs_range, acc, label='Training Accuracy', marker='o')
        plt.plot(epochs_range, val_acc, label='Validation Accuracy', marker='s')
        plt.title('Training vs Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

def archive_attendance():
    if os.path.exists('attendance.csv'):
        os.makedirs('archive', exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.rename('attendance.csv', f'archive/attendance_{timestamp}.csv')

def mark_attendance(name):
    now = datetime.now()
    dt_string = now.strftime('%Y-%m-%d,%H:%M:%S')
    with open('attendance.csv', 'a') as f:
        if os.stat('attendance.csv').st_size == 0:
            f.write('Name,Date,Time\n')
        f.write(f'{name},{dt_string}\n')

def evaluate_existing_model():
    show_eval = input("Do you want to evaluate the current model's accuracy? (y/n): ").strip().lower()
    if show_eval == 'y':
        model = load_model('models/face_model.h5')

        datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        val_data = datagen.flow_from_directory(
            'dataset',
            target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            seed=42
        )

        loss, acc = model.evaluate(val_data)
        print(f"[INFO] Validation Accuracy: {acc:.4f}")
        plt.bar(['Validation Accuracy'], [acc], color='skyblue')
        plt.ylim(0, 1)
        plt.title('Current Model Accuracy')
        plt.ylabel('Accuracy')
        plt.show()

def register_new_person():
    name = input("Enter new person’s name: ").strip()
    person_path = os.path.join('dataset', name)
    os.makedirs(person_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    count = 0

    print("[INFO] Press 'c' to start capturing, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
            if count < 50:
                img_path = os.path.join(person_path, f'{name}_{count + 1}.jpg')
                cv2.imwrite(img_path, face)
                count += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f'Captured: {count}/50', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.imshow("Registering", frame)
        key = cv2.waitKey(1)
        if key & 0xFF == ord('q') or count >= 50:
            break

    cap.release()
    cv2.destroyAllWindows()

    if count >= 50:
        return name
    else:
        return None

def load_face_model():
    model = load_model('models/face_model.h5')
    return model

def get_class_labels(dataset_dir='dataset'):
    return sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])

def recognize_and_mark():
    model = load_face_model()
    labels = get_class_labels()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)

    predictions = []

    for _ in range(RECOGNITION_FRAMES):
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        if len(faces) == 1:
            (x, y, w, h) = faces[0]
            face_img = frame[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
            img = img_to_array(face_img) / 255.0
            img = np.expand_dims(img, axis=0)
            preds = model.predict(img)[0]
            predictions.append(preds)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)
        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if predictions:
        avg_preds = np.mean(predictions, axis=0)
        pred_idx = np.argmax(avg_preds)
        confidence = avg_preds[pred_idx]

        if confidence > 0.7:
            name = labels[pred_idx]
            mark_attendance(name)
            print(f"[RECOGNIZED] {name} with confidence {confidence:.2f}")
        else:
            print(f"[INFO] Unrecognized face (confidence: {confidence:.2f})")
    else:
        print("[INFO] No face recognized across frames.")

def main():
    if input("Start a new attendance session? (y/n): ").lower() == 'y':
        archive_attendance()

    if input("Register a new person? (y/n): ").lower() == 'y':
        person = register_new_person()
        if person:
            retrain_model()
    else:
        recognize_and_mark()

    if input("Retrain model on existing data? (y/n): ").lower() == 'y':
        retrain_model()
    else:
        evaluate_existing_model()

if __name__ == "__main__":
    main()
