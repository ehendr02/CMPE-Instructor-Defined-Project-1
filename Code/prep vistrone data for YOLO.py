from pathlib import Path
from PIL import Image

# Folder containing your project
project = Path(r"C:\Users\ehendr02\Desktop\CMPE 401\IDP 1")

# Extracted dataset folders — the repeated names are intentional
train_folder = (
    project / "VisDrone2019-DET-train" / "VisDrone2019-DET-train"
)
val_folder = (
    project / "VisDrone2019-DET-val" / "VisDrone2019-DET-val"
)


def convert_labels(dataset_folder):
    images_folder = dataset_folder / "images"
    annotations_folder = dataset_folder / "annotations"
    labels_folder = dataset_folder / "labels"

    if not images_folder.is_dir() or not annotations_folder.is_dir():
        raise FileNotFoundError(
            f"Missing images or annotations folder in: {dataset_folder}"
        )

    labels_folder.mkdir(exist_ok=True)
    image_count = 0
    object_count = 0

    for image_path in sorted(images_folder.glob("*.jpg")):
        annotation_path = annotations_folder / f"{image_path.stem}.txt"

        if not annotation_path.exists():
            raise FileNotFoundError(f"Missing annotation: {annotation_path}")

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        yolo_labels = []

        for line in annotation_path.read_text().splitlines():
            if not line.strip():
                continue

            values = line.strip().rstrip(",").split(",")

            # VisDrone format:
            # left, top, width, height, score, class, truncation, occlusion
            left, top, width, height = map(float, values[:4])
            score = int(values[4])
            class_id = int(values[5])

            # Skip ignored regions and categories outside the 10 target classes
            if score == 0 or not 1 <= class_id <= 10:
                continue

            if width <= 0 or height <= 0:
                continue

            # YOLO class numbers start at 0 rather than 1
            yolo_class = class_id - 1

            # Convert to normalized center coordinates and box dimensions
            x_center = (left + width / 2) / image_width
            y_center = (top + height / 2) / image_height
            box_width = width / image_width
            box_height = height / image_height

            yolo_labels.append(
                f"{yolo_class} {x_center:.8f} {y_center:.8f} "
                f"{box_width:.8f} {box_height:.8f}"
            )

        label_path = labels_folder / f"{image_path.stem}.txt"
        label_path.write_text(
            "\n".join(yolo_labels) + ("\n" if yolo_labels else "")
        )

        image_count += 1
        object_count += len(yolo_labels)

    if image_count == 0:
        raise RuntimeError(f"No JPG images found in: {images_folder}")

    print(
        f"{dataset_folder.name}: converted {image_count} images, "
        f"{object_count} object labels"
    )


if __name__ == "__main__":

    test_folder = project / "VisDrone2019-DET-test-dev"

    convert_labels(test_folder)

    print("Test dataset preparation complete.")