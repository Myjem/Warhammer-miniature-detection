
import os
from collections import Counter
import yaml

def analyze_dataset(data_yaml_path='dataset_augmented2/data.yaml'):
    print("=" * 60)
    print("ANALIZA DATASETU")
    print("=" * 60)

    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    class_names = data['names']
    print(f"\nZnalezione klasy ({len(class_names)}):")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")

    train_images = data.get('train', '')

    possible_label_paths = [
        train_images.replace('images', 'labels'),
        '../dataset_augmented2/train/labels',
        '/dataset_augmented2/labels',
        './dataset_augmented2/train/labels',
    ]
    
    label_path = None
    for path in possible_label_paths:
        if os.path.exists(path):
            label_path = path
            break
    
    if label_path is None:
        print("\n Nie znaleziono folderu z labelami")
        print("Sprawdź ręcznie w Roboflow statystyki klas.")
        print("\n Możliwe ścieżki do sprawdzenia:")
        for p in possible_label_paths:
            print(f"  - {p}")
        return
    
    print(f"\nFolder z labelami: {label_path}")

    class_counts = Counter()
    total_objects = 0
    total_images = 0
    
    for label_file in os.listdir(label_path):
        if label_file.endswith('.txt'):
            total_images += 1
            with open(os.path.join(label_path, label_file), 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(float(parts[0]))
                        class_counts[class_id] += 1
                        total_objects += 1
    
    print(f"\nPrzeanalizowano {total_images} obrazów")
    print(f"Łączna liczba obiektów: {total_objects}")

    print("\n" + "-" * 60)
    print("ROZKŁAD KLAS:")
    print("-" * 60)
    print(f"{'Klasa':<20} {'Liczba':<10} {'%':<10} {'Status'}")
    print("-" * 60)
    
    max_count = max(class_counts.values()) if class_counts else 1
    
    for i, name in enumerate(class_names):
        count = class_counts.get(i, 0)
        percentage = (count / total_objects * 100) if total_objects > 0 else 0
        ratio = count / max_count if max_count > 0 else 0

        if ratio < 0.3:
            status = " MAŁO - wymaga augmentacji!"
        elif ratio < 0.6:
            status = "Średnio"
        else:
            status = "OK"

        bar = "█" * int(ratio * 20)
        
        print(f"{name:<20} {count:<10} {percentage:<10.1f} {status}")
        print(f"  {bar}")
    
    underrepresented = [
        class_names[i] for i, name in enumerate(class_names)
        if class_counts.get(i, 0) / max_count < 0.5
    ]
    
    if underrepresented:
        print("\nKlasy niedoreprezentowane:")
        for cls in underrepresented:
            print(f"   - {cls}")

    else:
        print("\nDataset jest zrównoważony")

if __name__ == '__main__':
    analyze_dataset()
