#!/usr/bin/env python3
"""
train_faceid.py
Train a face-id classifier from folders: data_dir/<class>/*.jpg
Saves a Keras .h5 model and a labels json (name -> index).
"""
import argparse
import json
import os
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def build_model(input_shape=(160,160,3), num_classes=10):
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights='imagenet', pooling='avg'
    )
    base.trainable = False
    x = base.output
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs=base.input, outputs=out)
    return model

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/faceid', help='Dataset root with one subfolder per class')
    p.add_argument('--out', default='models/faceid_model.h5', help='Output .h5 model path')
    p.add_argument('--labels', default='models/faceid_labels.json', help='Output labels json path (name->index)')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--target_size', type=int, nargs=2, default=(160,160))
    p.add_argument('--val_split', type=float, default=0.15)
    p.add_argument('--lr', type=float, default=1e-4)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"DATA_DIR not found: {data_dir.resolve()}")

    # ensure models dir exists
    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = Path(args.labels)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    # Image generators (with basic augment)
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.08,
        height_shift_range=0.08,
        shear_range=0.08,
        zoom_range=0.08,
        horizontal_flip=True,
        brightness_range=(0.8,1.2),
        validation_split=args.val_split
    )

    target_size = (args.target_size[0], args.target_size[1])

    train_flow = train_gen.flow_from_directory(
        str(data_dir),
        target_size=target_size,
        batch_size=args.batch,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    val_flow = train_gen.flow_from_directory(
        str(data_dir),
        target_size=target_size,
        batch_size=args.batch,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    # save label mapping (folder name -> index)
    label_map = train_flow.class_indices  # name -> index
    with open(str(labels_path), 'w') as f:
        json.dump(label_map, f, indent=2)
    print(f"[INFO] Saved labels to {labels_path}. Classes: {list(label_map.keys())}")

    num_classes = len(label_map)
    model = build_model(input_shape=(target_size[0], target_size[1], 3), num_classes=num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    ckpt = callbacks.ModelCheckpoint(str(out_path), monitor='val_accuracy', save_best_only=True, verbose=1)
    early = callbacks.EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True, verbose=1)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)

    steps_per_epoch = max(1, train_flow.samples // args.batch)
    validation_steps = max(1, val_flow.samples // args.batch)

    history = model.fit(
        train_flow,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_flow,
        validation_steps=validation_steps,
        callbacks=[ckpt, reduce_lr, early],
        verbose=1
    )

    # ensure final save (in case ModelCheckpoint didn't)
    model.save(str(out_path))
    print(f"[INFO] Final model saved to {out_path}")

if __name__ == '__main__':
    main()
