import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

import tensorflow as tf


def build_datasets(
    data_dir: Path,
    img_size: int,
    batch_size: int,
    seed: int,
    class_names: Optional[List[str]],
    val_split: float,
):
    if val_split and val_split > 0:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="int",
            validation_split=val_split,
            subset="training",
            seed=seed,
            image_size=(img_size, img_size),
            batch_size=batch_size,
            shuffle=True,
            class_names=class_names,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="int",
            validation_split=val_split,
            subset="validation",
            seed=seed,
            image_size=(img_size, img_size),
            batch_size=batch_size,
            shuffle=False,
            class_names=class_names,
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="int",
            seed=seed,
            image_size=(img_size, img_size),
            batch_size=batch_size,
            shuffle=True,
            class_names=class_names,
        )
        val_ds = None

    class_names = list(train_ds.class_names)
    autotune = tf.data.AUTOTUNE

    aug = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.12),
        ]
    )

    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    def train_map(x, y):
        x = tf.cast(x, tf.float32)
        x = aug(x, training=True)
        x = preprocess(x)
        return x, y

    def val_map(x, y):
        x = tf.cast(x, tf.float32)
        x = preprocess(x)
        return x, y

    train_ds = train_ds.map(train_map, num_parallel_calls=autotune).prefetch(autotune)
    if val_ds is not None:
        val_ds = val_ds.map(val_map, num_parallel_calls=autotune).prefetch(autotune)
    return train_ds, val_ds, class_names


def build_model(img_size: int, num_classes: int, dropout: float):
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), dtype=tf.float32)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
        name="backbone",
    )
    base.trainable = False
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def fine_tune(model: tf.keras.Model, unfreeze_from: int):
    try:
        base = model.get_layer("backbone")
    except ValueError:
        return
    base.trainable = True
    for layer in base.layers[:unfreeze_from]:
        layer.trainable = False


def train(args):
    tf.keras.utils.set_random_seed(args.seed)
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    healthy_dir = data_dir / "Sehat"
    sick_dir = data_dir / "Sakit"
    if not healthy_dir.exists() or not sick_dir.exists():
        raise SystemExit('Dataset harus punya folder "Sehat" dan "Sakit".')

    exts = {".jpg", ".jpeg", ".png"}
    sehat_count = sum(1 for p in healthy_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    sakit_count = sum(1 for p in sick_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    total = sehat_count + sakit_count
    val_split = 0.2 if total >= 10 and sehat_count >= 5 and sakit_count >= 5 else 0.0

    train_ds, val_ds, class_names = build_datasets(
        data_dir,
        args.img_size,
        args.batch_size,
        args.seed,
        class_names=["Sehat", "Sakit"],
        val_split=val_split,
    )

    with open(out_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    model = build_model(args.img_size, num_classes=len(class_names), dropout=args.dropout)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="acc"),
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2"),
        ],
    )

    monitor = "val_acc" if val_ds is not None else "acc"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(out_dir / "best.keras"),
            monitor=monitor,
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=2, min_lr=1e-6),
    ]

    fit_kwargs = {"epochs": args.epochs, "callbacks": callbacks}
    if val_ds is not None:
        fit_kwargs["validation_data"] = val_ds
    history_1 = model.fit(train_ds, **fit_kwargs)

    fine_tune(model, unfreeze_from=args.unfreeze_from)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    fit_kwargs_2 = {"epochs": args.fine_tune_epochs, "callbacks": callbacks}
    if val_ds is not None:
        fit_kwargs_2["validation_data"] = val_ds
    history_2 = model.fit(train_ds, **fit_kwargs_2)

    model.save(out_dir / "saved_model", include_optimizer=False)
    model.save(out_dir / "final.keras", include_optimizer=False)

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(
            {"stage1": history_1.history, "stage2": history_2.history, "class_names": class_names},
            f,
            ensure_ascii=False,
        )

    print("Selesai.")
    print("class_names:", class_names)
    print("SavedModel:", str(out_dir / "saved_model"))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "output"))
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--fine-tune-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--fine-tune-lr", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--unfreeze-from", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not os.path.isdir(args.data_dir):
        raise SystemExit(f"Folder data tidak ditemukan: {args.data_dir}")
    train(args)
