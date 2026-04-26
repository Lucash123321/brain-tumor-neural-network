import argparse
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from train_model import IMG_SIZE, build_binary_dirs, evaluate_and_save_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("models/brain_tumor_vgg16.h5"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    args.reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model}")
    model = tf.keras.models.load_model(args.model)

    with tempfile.TemporaryDirectory() as tmp:
        test_dst = Path(tmp) / "test"
        build_binary_dirs(args.data_dir / "Testing", test_dst)

        test_gen = ImageDataGenerator(preprocessing_function=preprocess_input)
        test_flow = test_gen.flow_from_directory(
            test_dst, target_size=IMG_SIZE, batch_size=args.batch_size,
            class_mode="categorical", shuffle=False,
        )

        evaluate_and_save_metrics(model, test_flow, args.reports_dir)


if __name__ == "__main__":
    main()
