"""
Модуль с трансформациями для аугментации данных.
Содержит пайплайны для обучения и валидации.
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms():
    """
    Создаёт пайплайн трансформаций для обучения.
    Включает аугментации: flip, rotate, brightness/contrast, normalize.
    
    Returns:
        Compose: Пайплайн трансформаций albumentations.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1, 
            scale_limit=0.2, 
            rotate_limit=30, 
            p=0.5
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.2, 
            contrast_limit=0.2, 
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=10, 
            sat_shift_limit=20, 
            val_shift_limit=10, 
            p=0.5
        ),
        A.CoarseDropout(
            max_holes=4, 
            max_height=32, 
            max_width=32, 
            p=0.5
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


def get_val_transforms():
    """
    Создаёт пайплайн трансформаций для валидации/тестирования.
    Включает только нормализацию и конвертацию в тензор.
    
    Returns:
        Compose: Пайплайн трансформаций albumentations.
    """
    return A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])
