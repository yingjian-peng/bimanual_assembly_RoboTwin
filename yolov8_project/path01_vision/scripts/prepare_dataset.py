"""Split labeled raw images into the YOLO directory structure.

Before running this script, create one YOLO-format .txt file in
raw_d435/labels for every image that contains a dish. Empty label files are
valid for images that intentionally contain no target.
"""

from pathlib import Path
import random
import shutil


ROOT = Path(__file__).resolve().parents[1]
RAW_IMAGES = ROOT / "raw_d435" / "images"
RAW_LABELS = ROOT / "raw_d435" / "labels"
DATASET = ROOT / "dataset" / "dish"
VAL_RATIO = 0.2
SEED = 42


def main() -> None:
    images = sorted(
        p for p in RAW_IMAGES.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise SystemExit(f"No images found in {RAW_IMAGES}")

    missing = [p.name for p in images if not (RAW_LABELS / f"{p.stem}.txt").exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} label files are missing. First missing: {missing[0]}"
        )

    random.seed(SEED)
    random.shuffle(images)
    val_count = max(1, round(len(images) * VAL_RATIO))
    splits = {"val": images[:val_count], "train": images[val_count:]}

    for split, split_images in splits.items():
        image_dir = DATASET / "images" / split
        label_dir = DATASET / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for image in split_images:
            shutil.copy2(image, image_dir / image.name)
            shutil.copy2(RAW_LABELS / f"{image.stem}.txt", label_dir / f"{image.stem}.txt")

    print(f"Prepared {len(images)} images: {len(splits['train'])} train, {len(splits['val'])} val")
    print(f"Dataset YAML: {DATASET / 'data.yaml'}")


if __name__ == "__main__":
    main()
