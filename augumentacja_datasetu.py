
import cv2
import numpy as np
import os
import shutil
from pathlib import Path
from collections import Counter
import random

try:
    import albumentations as A
except ImportError:
    print("Instaluję albumentations...")
    os.system("pip install albumentations")
    import albumentations as A


DATASET_PATH = "./dataset_zdjecia_boxed"

BASE_MULTIPLIER = 2
MINORITY_BOOST = 4

OUTPUT_PATH = "./dataset_augmented2"

# =====================================================


def fix_bbox(bbox):
    x_center, y_center, width, height = bbox

    x_center = max(0.001, min(0.999, x_center))
    y_center = max(0.001, min(0.999, y_center))
    width = max(0.001, min(0.999, width))
    height = max(0.001, min(0.999, height))

    x_min = x_center - width / 2
    x_max = x_center + width / 2
    y_min = y_center - height / 2
    y_max = y_center + height / 2

    if x_min < 0:
        width = width + x_min * 2
        x_center = width / 2
    if x_max > 1:
        width = width - (x_max - 1) * 2
        x_center = 1 - width / 2
    if y_min < 0:
        height = height + y_min * 2
        y_center = height / 2
    if y_max > 1:
        height = height - (y_max - 1) * 2
        y_center = 1 - height / 2

    x_center = max(0.001, min(0.999, x_center))
    y_center = max(0.001, min(0.999, y_center))
    width = max(0.001, min(0.998, width))
    height = max(0.001, min(0.998, height))

    return [x_center, y_center, width, height]


def is_valid_bbox(bbox):
    x_center, y_center, width, height = bbox

    if width <= 0 or height <= 0:
        return False
    if width > 1 or height > 1:
        return False

    x_min = x_center - width / 2
    x_max = x_center + width / 2
    y_min = y_center - height / 2
    y_max = y_center + height / 2

    if x_min < 0 or x_max > 1 or y_min < 0 or y_max > 1:
        return False

    return True


def load_and_fix_labels(label_path):
    bboxes = []
    class_labels = []
    fixed_count = 0

    if not os.path.exists(label_path):
        return bboxes, class_labels, 0

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                bbox = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]

                if not is_valid_bbox(bbox):
                    bbox = fix_bbox(bbox)
                    fixed_count += 1

                if is_valid_bbox(bbox):
                    bboxes.append(bbox)
                    class_labels.append(class_id)

    return bboxes, class_labels, fixed_count


def load_class_names(dataset_path):
    yaml_path = os.path.join(dataset_path, "data.yaml")
    if os.path.exists(yaml_path):
        with open(yaml_path, 'r') as f:
            for line in f:
                if line.strip().startswith("names:"):
                    names_str = line.split(":", 1)[1].strip()
                    try:
                        names = eval(names_str)
                        return names
                    except:
                        pass
    return None


def analyze_dataset(dataset_path):
    train_labels = os.path.join(dataset_path, "train", "labels")

    if not os.path.exists(train_labels):
        print(f"Nie znaleziono folderu: {train_labels}")
        return None, None

    class_counts = Counter()
    image_classes = {}

    for label_file in os.listdir(train_labels):
        if label_file.endswith('.txt'):
            image_name = label_file.replace('.txt', '')
            image_classes[image_name] = []

            with open(os.path.join(train_labels, label_file), 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1
                        if class_id not in image_classes[image_name]:
                            image_classes[image_name].append(class_id)

    return class_counts, image_classes


def get_augmentation_pipeline():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.7, border_mode=cv2.BORDER_CONSTANT),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
        A.GaussianBlur(blur_limit=(1, 3), p=0.3),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.5),
    ], bbox_params=A.BboxParams(
        format='yolo',
        label_fields=['class_labels'],
        min_visibility=0.3
    ))


def get_simple_augmentation():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=10, p=0.5, border_mode=cv2.BORDER_CONSTANT),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    ])


def augment_image(image_path, label_path, output_image_path, output_label_path, transform, simple_transform):
    image = cv2.imread(image_path)
    if image is None:
        return False, "nie można wczytać obrazu"

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    bboxes, class_labels, fixed_count = load_and_fix_labels(label_path)

    try:
        if bboxes:
            transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
        else:
            transformed = simple_transform(image=image)
            transformed['bboxes'] = []
            transformed['class_labels'] = []

    except Exception as e:
        try:
            transformed = simple_transform(image=image)
            transformed['bboxes'] = bboxes
            transformed['class_labels'] = class_labels
        except Exception as e2:
            return False, str(e2)

    aug_image = cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_image_path, aug_image)

    with open(output_label_path, 'w') as f:
        for bbox, class_id in zip(transformed['bboxes'], transformed['class_labels']):
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                x_center, y_center, width, height = bbox[:4]
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                width = max(0.001, min(1, width))
                height = max(0.001, min(1, height))
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

    return True, None


def copy_and_fix_files(src_folder, dst_folder):
    images_src = os.path.join(src_folder, 'images')
    labels_src = os.path.join(src_folder, 'labels')
    images_dst = os.path.join(dst_folder, 'images')
    labels_dst = os.path.join(dst_folder, 'labels')

    os.makedirs(images_dst, exist_ok=True)
    os.makedirs(labels_dst, exist_ok=True)

    fixed_total = 0

    if os.path.exists(images_src):
        for img_file in os.listdir(images_src):
            shutil.copy2(os.path.join(images_src, img_file), os.path.join(images_dst, img_file))

            img_name = os.path.splitext(img_file)[0]
            label_src = os.path.join(labels_src, img_name + '.txt')
            label_dst = os.path.join(labels_dst, img_name + '.txt')

            if os.path.exists(label_src):
                bboxes, class_labels, fixed = load_and_fix_labels(label_src)
                fixed_total += fixed

                with open(label_dst, 'w') as f:
                    for bbox, class_id in zip(bboxes, class_labels):
                        f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

    return fixed_total


def main():
    print("=" * 60)
    print("AUGMENTACJA DATASETU")
    print("=" * 60)

    if not os.path.exists(DATASET_PATH):
        print(f"\nNie znaleziono datasetu: {DATASET_PATH}")
        return

    class_names = load_class_names(DATASET_PATH)
    if class_names:
        print(f"\nKlasy: {class_names}")

    print("\nAnaliza rozkładu klas")
    class_counts, image_classes = analyze_dataset(DATASET_PATH)

    if class_counts is None:
        return

    max_count = max(class_counts.values()) if class_counts else 1
    print("\nRozkład klas:")
    print("-" * 40)

    minority_classes = []
    for class_id in sorted(class_counts.keys()):
        count = class_counts[class_id]
        ratio = count / max_count
        name = class_names[class_id] if class_names and class_id < len(class_names) else f"class_{class_id}"
        bar = "█" * int(ratio * 15)
        print(f"  {name:<15} {count:>4} {bar}")

        if ratio < 0.5:
            minority_classes.append(class_id)

    minority_images = set()
    for img_name, classes in image_classes.items():
        for cls in classes:
            if cls in minority_classes:
                minority_images.add(img_name)
                break

    print(f"\nKlasy mniejszościowe: {len(minority_classes)}")
    print(f"Zdjęcia z klasami mniejszościowymi: {len(minority_images)}")

    if os.path.exists(OUTPUT_PATH):
        shutil.rmtree(OUTPUT_PATH)

    for split in ['train', 'valid', 'test']:
        os.makedirs(os.path.join(OUTPUT_PATH, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_PATH, split, 'labels'), exist_ok=True)

    print("\n Kopiowanie i naprawa valid/test")
    for split in ['valid', 'test']:
        src = os.path.join(DATASET_PATH, split)
        dst = os.path.join(OUTPUT_PATH, split)
        if os.path.exists(src):
            fixed = copy_and_fix_files(src, dst)
            if fixed > 0:
                print(f"  {split}: naprawiono {fixed} błędnych labeli")

    print("Kopiowanie i naprawa train")
    fixed = copy_and_fix_files(
        os.path.join(DATASET_PATH, 'train'),
        os.path.join(OUTPUT_PATH, 'train')
    )
    if fixed > 0:
        print(f"  train: naprawiono {fixed} błędnych labeli")

    print(f"\nAugmentacja...")
    print(f"  Base: {BASE_MULTIPLIER}x dla wszystkich")
    print(f"  Boost: +{MINORITY_BOOST}x dla klas mniejszościowych")

    transform = get_augmentation_pipeline()
    simple_transform = get_simple_augmentation()

    train_images = os.path.join(DATASET_PATH, 'train', 'images')
    train_labels = os.path.join(DATASET_PATH, 'train', 'labels')

    total_created = 0
    errors = 0

    image_files = [f for f in os.listdir(train_images) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    total_files = len(image_files)

    for idx, img_file in enumerate(image_files):
        img_name = os.path.splitext(img_file)[0]
        img_ext = os.path.splitext(img_file)[1]

        img_path = os.path.join(train_images, img_file)
        label_path = os.path.join(train_labels, img_name + '.txt')

        num_augmentations = BASE_MULTIPLIER
        if img_name in minority_images:
            num_augmentations += MINORITY_BOOST

        for i in range(num_augmentations):
            aug_img_name = f"{img_name}_aug{i}{img_ext}"
            aug_label_name = f"{img_name}_aug{i}.txt"

            out_img_path = os.path.join(OUTPUT_PATH, 'train', 'images', aug_img_name)
            out_label_path = os.path.join(OUTPUT_PATH, 'train', 'labels', aug_label_name)

            success, error = augment_image(img_path, label_path, out_img_path, out_label_path, transform, simple_transform)
            if success:
                total_created += 1
            else:
                errors += 1

        if (idx + 1) % 50 == 0 or idx == total_files - 1:
            print(f"  Postęp: {idx + 1}/{total_files} ({total_created} utworzono, {errors} błędów)")

    src_yaml = os.path.join(DATASET_PATH, 'data.yaml')
    dst_yaml = os.path.join(OUTPUT_PATH, 'data.yaml')
    if os.path.exists(src_yaml):
        with open(src_yaml, 'r') as f:
            content = f.read()
        content = content.replace('../train', './train')
        content = content.replace('../valid', './valid')
        content = content.replace('../test', './test')
        with open(dst_yaml, 'w') as f:
            f.write(content)

    print("\n" + "=" * 60)
    print("GOTOWE")
    print("=" * 60)

    train_count = len([f for f in os.listdir(os.path.join(OUTPUT_PATH, 'train', 'images')) if f.endswith(('.jpg', '.jpeg', '.png'))])

    print(f"\nWynik:")
    print(f"  Train: {train_count} zdjęć")
    print(f"  Błędy: {errors}")
    print(f"\nDataset zapisany w: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()