# scripts/train_emotion.py
import os, json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import argparse

def build_emotion_model(input_shape, n_classes):
    m = Sequential([
        Conv2D(32,(3,3),activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        Conv2D(64,(3,3),activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        Conv2D(128,(3,3),activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        Flatten(),
        Dense(128,activation='relu'),
        Dropout(0.5),
        Dense(n_classes,activation='softmax')
    ])
    m.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return m

def main(data_dir='data/emotion', epochs=20, batch_size=64, out='models/emotion_model.h5'):
    # data_dir should contain subfolders like train/<emotion>/ and validation/<emotion>/ or train/ and test/
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'test')  # some zips use 'test', some 'val'
    if not os.path.exists(train_dir):
        raise SystemExit(f"Train dir not found: {train_dir}")

    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
                                 rotation_range=10, width_shift_range=0.1, height_shift_range=0.1,
                                 horizontal_flip=True)

    train_gen = datagen.flow_from_directory(train_dir, target_size=(48,48), color_mode='grayscale',
                                           batch_size=batch_size, class_mode='categorical', subset='training')
    val_gen = datagen.flow_from_directory(train_dir, target_size=(48,48), color_mode='grayscale',
                                         batch_size=batch_size, class_mode='categorical', subset='validation')

    n_classes = train_gen.num_classes
    print("Emotion classes:", train_gen.class_indices)
    model = build_emotion_model((48,48,1), n_classes)
    model.summary()
    model.fit(train_gen, epochs=epochs, validation_data=val_gen)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model.save(out)
    # Save class order
    class_order = {k: v for k, v in sorted(train_gen.class_indices.items(), key=lambda kv: kv[1])}
    with open('models/emotion_labels.json','w') as f:
        json.dump(class_order, f)
    print("Saved emotion model to:", out)
    print("Saved emotion class order to: models/emotion_labels.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/emotion')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--out', default='models/emotion_model.h5')
    args = parser.parse_args()
    main(args.data_dir, args.epochs, args.batch, args.out)
