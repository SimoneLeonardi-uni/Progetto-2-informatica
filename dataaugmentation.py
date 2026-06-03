
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import TensorDataset
from torchvision import transforms


#data augmentation: trasformazioni per aumentare la varietà dei dati e migliorare la robustezza del modello
def get_augmentation_transform(image_size: int = 128):
    # trasformazioni casuali per aumentare la varietà dei dati e migliorare robustezza
    return transforms.Compose(
        [
            transforms.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def get_resize_transform(image_size: int = 128):
    # Serve per avere input uniforme
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

# Classe per caricare i dati dal dataset organizzato in cartelle (sharp/blurred) e suddiviso in train/val/test
class BlurDataloader(object):
    def __init__(self, dataset_filepath: str):
        self.dataset_filepath = dataset_filepath

    def read_images_labels(self, dataset_filepath: str) -> Tuple[list, list]:
        images = []
        labels = []

        dataset_path = Path(dataset_filepath)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

        class_to_label = {
            "sharp": 0,
            "blurred": 1,
        }

        for class_name, label in class_to_label.items():
            class_path = dataset_path / class_name
            if not class_path.exists():
                continue

            for image_path in sorted(class_path.iterdir()):
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                    continue
                images.append(str(image_path))
                labels.append(label)

        return images, labels
    
    # Carica i dati suddivisi in train/val/test e restituisce tuple di liste (immagini, etichette) 

    def load_data(self) -> Tuple[Tuple[list, list], Tuple[list, list], Tuple[list, list]]:
        train_path = Path(self.dataset_filepath) / "train"
        val_path = train_path / "val"
        test_path = Path(self.dataset_filepath) / "test"

        x_train, y_train = self.read_images_labels(train_path)
        x_val, y_val = self.read_images_labels(val_path)
        x_test, y_test = self.read_images_labels(test_path)

        return (x_train, y_train), (x_val, y_val), (x_test, y_test)



def preprocess_data(x, y, training: bool = False, augmentation: bool = False, image_size: int = 128):
    if training and augmentation:
        transform = get_augmentation_transform(image_size)
    else:
        transform = get_resize_transform(image_size)

    x_tensors = []
    for image_path in x:
        image = Image.open(image_path).convert("RGB")
        x_tensors.append(transform(image))

    x_tensor = torch.stack(x_tensors)
    y_tensor = torch.tensor(np.array(y), dtype=torch.long)
    return TensorDataset(x_tensor, y_tensor)
