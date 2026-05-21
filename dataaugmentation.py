
from torchvision import transforms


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
    # trasformazione deterministica usata quando non si applica augmentation
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
