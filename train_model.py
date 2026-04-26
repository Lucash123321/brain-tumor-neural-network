import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

plt.rcParams["font.family"] = "DejaVu Sans"

IMG_SIZE = (224, 224)
NORMAL_CLASS = "notumor"

LABEL_RU = {"tumor": "Опухоль", "normal": "Норма"}


def build_binary_dirs(src_dir: Path, dst_dir: Path) -> None:
    tumor_dir = dst_dir / "tumor"
    normal_dir = dst_dir / "normal"
    tumor_dir.mkdir(parents=True, exist_ok=True)
    normal_dir.mkdir(parents=True, exist_ok=True)

    for cls_dir in src_dir.iterdir():
        if not cls_dir.is_dir():
            continue
        target = normal_dir if cls_dir.name.lower() == NORMAL_CLASS else tumor_dir
        for img in cls_dir.iterdir():
            if img.is_file():
                link = target / f"{cls_dir.name}_{img.name}"
                if not link.exists():
                    try:
                        os.symlink(img.resolve(), link)
                    except OSError:
                        shutil.copy2(img, link)


def build_model() -> tf.keras.Model:
    base = VGG16(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(1024, activation="relu")(x)
    x = layers.Dense(1024, activation="relu")(x)
    x = layers.Dense(512, activation="relu")(x)
    outputs = layers.Dense(2, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="brain_tumor_vgg16")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_head_model(feature_dim: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(feature_dim,))
    x = layers.Dense(1024, activation="relu")(inputs)
    x = layers.Dense(1024, activation="relu")(x)
    x = layers.Dense(512, activation="relu")(x)
    outputs = layers.Dense(2, activation="softmax")(x)
    head = models.Model(inputs, outputs, name="brain_tumor_head")
    head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return head


def assemble_full_model(head: tf.keras.Model) -> tf.keras.Model:
    base = VGG16(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = head(x)
    full = models.Model(inputs, outputs, name="brain_tumor_vgg16")
    full.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return full


def extract_features(directory: Path, batch_size: int) -> tuple:
    base = VGG16(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3), pooling="avg")
    base.trainable = False
    gen = ImageDataGenerator(preprocessing_function=preprocess_input)
    flow = gen.flow_from_directory(
        directory, target_size=IMG_SIZE, batch_size=batch_size,
        class_mode="categorical", shuffle=False,
    )
    print(f"Extracting features from {directory} ({flow.samples} images)...")
    features = base.predict(flow, verbose=1)
    labels = flow.classes
    return features, labels, flow.class_indices, flow.filenames


def plot_history(history_dict: dict, out_dir: Path) -> None:
    h = history_dict
    epochs = range(1, len(h["loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, h["loss"], "o-", label="Обучение")
    axes[0].plot(epochs, h["val_loss"], "o-", label="Валидация")
    axes[0].set_title("Функция потерь")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Потери")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, h["accuracy"], "o-", label="Обучение")
    axes[1].plot(epochs, h["val_accuracy"], "o-", label="Валидация")
    axes[1].set_title("Точность (Accuracy)")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Точность")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    if "auc" in h:
        axes[2].plot(epochs, h["auc"], "o-", label="Обучение")
        axes[2].plot(epochs, h["val_auc"], "o-", label="Валидация")
        axes[2].set_title("AUC (площадь под ROC)")
        axes[2].set_xlabel("Эпоха")
        axes[2].set_ylabel("AUC")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = out_dir / "training_curves.png"
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved training curves: {path}")


def plot_confusion_matrix(cm: np.ndarray, labels_ru: list, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels_ru)))
    ax.set_yticks(range(len(labels_ru)))
    ax.set_xticklabels(labels_ru)
    ax.set_yticklabels(labels_ru)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок (тестовая выборка)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    path = out_dir / "confusion_matrix.png"
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved confusion matrix: {path}")


def plot_roc(y_true: np.ndarray, y_score: np.ndarray, out_dir: Path) -> float:
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"VGG16 (AUC = {auc:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Случайный классификатор")
    ax.set_xlabel("Доля ложноположительных (FPR)")
    ax.set_ylabel("Доля истинноположительных (TPR)")
    ax.set_title("ROC-кривая (тестовая выборка)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = out_dir / "roc_curve.png"
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved ROC curve: {path}")
    return auc


def evaluate_and_save_metrics(model, test_flow, out_dir: Path) -> dict:
    class_indices = test_flow.class_indices
    idx_to_label = {v: k for k, v in class_indices.items()}
    labels_en = [idx_to_label[i] for i in range(len(idx_to_label))]
    labels_ru = [LABEL_RU.get(l, l) for l in labels_en]
    tumor_idx = class_indices.get("tumor", 1)

    y_true = test_flow.classes
    probs = model.predict(test_flow, verbose=1)
    y_pred = probs.argmax(axis=1)
    y_score = probs[:, tumor_idx]
    y_true_bin = (y_true == tumor_idx).astype(int)
    y_pred_bin = (y_pred == tumor_idx).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    f1_tumor = f1_score(y_true_bin, y_pred_bin)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    precision_tumor = precision_score(y_true_bin, y_pred_bin)
    recall_tumor = recall_score(y_true_bin, y_pred_bin)
    auc = plot_roc(y_true_bin, y_score, out_dir)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, labels_ru, out_dir)

    report_text = classification_report(y_true, y_pred, target_names=labels_en, digits=4)
    print("\n=== Classification report ===")
    print(report_text)

    metrics = {
        "accuracy": float(accuracy),
        "f1_tumor": float(f1_tumor),
        "f1_macro": float(f1_macro),
        "precision_tumor": float(precision_tumor),
        "recall_tumor": float(recall_tumor),
        "roc_auc": float(auc),
        "confusion_matrix": cm.tolist(),
        "labels_en": labels_en,
        "labels_ru": labels_ru,
        "tumor_idx": int(tumor_idx),
        "test_size": int(len(y_true)),
    }

    metrics_path = out_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved metrics: {metrics_path}")

    report_path = out_dir / "classification_report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Saved classification report: {report_path}")

    preds_path = out_dir / "test_predictions.npz"
    np.savez(
        preds_path,
        y_true=y_true,
        y_true_bin=y_true_bin,
        y_pred=y_pred,
        y_pred_bin=y_pred_bin,
        y_score=y_score,
        probs=probs,
        filenames=np.array(test_flow.filenames),
    )
    print(f"Saved raw test predictions: {preds_path}")

    print("\n=== Сводка метрик ===")
    print(f"  Accuracy:        {accuracy:.4f}")
    print(f"  F1 (опухоль):    {f1_tumor:.4f}")
    print(f"  F1 (macro):      {f1_macro:.4f}")
    print(f"  Precision (оп.): {precision_tumor:.4f}")
    print(f"  Recall (оп.):    {recall_tumor:.4f}")
    print(f"  ROC-AUC:         {auc:.4f}")

    return metrics


def train_fast(args) -> None:
    cache_dir = args.reports_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_cache = cache_dir / "train_features.npz"
    test_cache = cache_dir / "test_features.npz"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        train_dst = tmp_path / "train"
        test_dst = tmp_path / "test"
        build_binary_dirs(args.data_dir / "Training", train_dst)
        build_binary_dirs(args.data_dir / "Testing", test_dst)

        if train_cache.exists() and not args.refresh_cache:
            print(f"Loading cached train features: {train_cache}")
            d = np.load(train_cache, allow_pickle=True)
            X_train, y_train = d["features"], d["labels"]
            class_indices = {k: int(v) for k, v in zip(d["cls_keys"], d["cls_vals"])}
        else:
            X_train, y_train, class_indices, _ = extract_features(train_dst, args.batch_size)
            np.savez(train_cache, features=X_train, labels=y_train,
                     cls_keys=list(class_indices.keys()),
                     cls_vals=list(class_indices.values()))

        if test_cache.exists() and not args.refresh_cache:
            print(f"Loading cached test features: {test_cache}")
            d = np.load(test_cache, allow_pickle=True)
            X_test, y_test = d["features"], d["labels"]
            test_class_indices = {k: int(v) for k, v in zip(d["cls_keys"], d["cls_vals"])}
            test_filenames = list(d["filenames"])
        else:
            X_test, y_test, test_class_indices, test_filenames = extract_features(test_dst, args.batch_size)
            np.savez(test_cache, features=X_test, labels=y_test,
                     cls_keys=list(test_class_indices.keys()),
                     cls_vals=list(test_class_indices.values()),
                     filenames=np.array(test_filenames))

    rng = np.random.default_rng(42)
    idx = np.arange(len(X_train))
    rng.shuffle(idx)
    val_size = int(len(idx) * 0.15)
    val_idx, train_idx = idx[:val_size], idx[val_size:]
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    class_weight = dict(enumerate(cw))
    print(f"Class indices: {class_indices}")
    print(f"Class weights: {class_weight}")

    y_tr_oh = tf.keras.utils.to_categorical(y_tr, num_classes=2)
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=2)

    head = build_head_model(X_train.shape[1])
    head.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-6),
    ]

    history = head.fit(
        X_tr, y_tr_oh,
        validation_data=(X_val, y_val_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    history_dict = {k: [float(v) for v in vs] for k, vs in history.history.items()}
    history_path = args.reports_dir / "history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history_dict, f, ensure_ascii=False, indent=2)
    print(f"Saved history: {history_path}")
    plot_history(history_dict, args.reports_dir)

    full_model = assemble_full_model(head)
    full_model.save(args.output)

    idx_to_label = {v: k for k, v in test_class_indices.items()}
    labels_en = [idx_to_label[i] for i in range(len(idx_to_label))]
    labels_ru = [LABEL_RU.get(l, l) for l in labels_en]
    tumor_idx = test_class_indices.get("tumor", 1)

    print("\n=== Evaluation on test set ===")
    probs = head.predict(X_test, verbose=1)
    y_pred = probs.argmax(axis=1)
    y_score = probs[:, tumor_idx]
    y_true_bin = (y_test == tumor_idx).astype(int)
    y_pred_bin = (y_pred == tumor_idx).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    f1_tumor = f1_score(y_true_bin, y_pred_bin)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    precision_tumor = precision_score(y_true_bin, y_pred_bin)
    recall_tumor = recall_score(y_true_bin, y_pred_bin)
    auc = plot_roc(y_true_bin, y_score, args.reports_dir)
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, labels_ru, args.reports_dir)
    report_text = classification_report(y_test, y_pred, target_names=labels_en, digits=4)
    print(report_text)

    metrics = {
        "accuracy": float(accuracy),
        "f1_tumor": float(f1_tumor),
        "f1_macro": float(f1_macro),
        "precision_tumor": float(precision_tumor),
        "recall_tumor": float(recall_tumor),
        "roc_auc": float(auc),
        "confusion_matrix": cm.tolist(),
        "labels_en": labels_en,
        "labels_ru": labels_ru,
        "tumor_idx": int(tumor_idx),
        "test_size": int(len(y_test)),
        "mode": "fast",
    }
    with (args.reports_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with (args.reports_dir / "classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(report_text)
    np.savez(
        args.reports_dir / "test_predictions.npz",
        y_true=y_test, y_true_bin=y_true_bin,
        y_pred=y_pred, y_pred_bin=y_pred_bin,
        y_score=y_score, probs=probs,
        filenames=np.array(test_filenames),
    )

    idx_path = args.output.with_suffix(".classes.txt")
    with idx_path.open("w", encoding="utf-8") as f:
        for cls, idx in sorted(class_indices.items(), key=lambda x: x[1]):
            f.write(f"{idx}\t{cls}\n")

    print("\n=== Сводка метрик ===")
    print(f"  Accuracy:        {accuracy:.4f}")
    print(f"  F1 (опухоль):    {f1_tumor:.4f}")
    print(f"  F1 (macro):      {f1_macro:.4f}")
    print(f"  Precision (оп.): {precision_tumor:.4f}")
    print(f"  Recall (оп.):    {recall_tumor:.4f}")
    print(f"  ROC-AUC:         {auc:.4f}")
    print(f"\nSaved model: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("models/brain_tumor_vgg16.h5"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--fast", action="store_true",
                        help="Pre-extract VGG16 features and train only the head (much faster, no augmentation)")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="Force re-extraction of cached features in --fast mode")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    if args.fast:
        train_fast(args)
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        train_dst = tmp_path / "train"
        test_dst = tmp_path / "test"
        build_binary_dirs(args.data_dir / "Training", train_dst)
        build_binary_dirs(args.data_dir / "Testing", test_dst)

        train_gen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            brightness_range=(0.85, 1.15),
            horizontal_flip=True,
            validation_split=0.15,
        )
        test_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

        train_flow = train_gen.flow_from_directory(
            train_dst, target_size=IMG_SIZE, batch_size=args.batch_size,
            class_mode="categorical", subset="training", shuffle=True,
        )
        val_flow = train_gen.flow_from_directory(
            train_dst, target_size=IMG_SIZE, batch_size=args.batch_size,
            class_mode="categorical", subset="validation", shuffle=False,
        )
        test_flow = test_gen.flow_from_directory(
            test_dst, target_size=IMG_SIZE, batch_size=args.batch_size,
            class_mode="categorical", shuffle=False,
        )

        classes = train_flow.classes
        cw = compute_class_weight("balanced", classes=np.unique(classes), y=classes)
        class_weight = dict(enumerate(cw))
        print(f"Class indices: {train_flow.class_indices}")
        print(f"Class weights: {class_weight}")

        model = build_model()
        model.summary()

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-6),
            ModelCheckpoint(str(args.output), monitor="val_accuracy", save_best_only=True),
        ]

        history = model.fit(
            train_flow,
            validation_data=val_flow,
            epochs=args.epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )

        history_dict = {k: [float(v) for v in vs] for k, vs in history.history.items()}
        history_path = args.reports_dir / "history.json"
        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history_dict, f, ensure_ascii=False, indent=2)
        print(f"Saved history: {history_path}")

        plot_history(history_dict, args.reports_dir)

        print("\n=== Evaluation on test set ===")
        evaluate_and_save_metrics(model, test_flow, args.reports_dir)

        idx_path = args.output.with_suffix(".classes.txt")
        with idx_path.open("w", encoding="utf-8") as f:
            for cls, idx in sorted(train_flow.class_indices.items(), key=lambda x: x[1]):
                f.write(f"{idx}\t{cls}\n")
        print(f"Saved model: {args.output}")
        print(f"Saved class index: {idx_path}")


if __name__ == "__main__":
    main()
