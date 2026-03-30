"""
Модуль для загрузки и подготовки данных.
Содержит функции для сбора файлов и создания DataLoader.
"""
import os
import numpy as np
from glob import glob
from torch.utils.data import DataLoader, WeightedRandomSampler


def collect_subclass_data(root_path):
    """
    Собирает все изображения из вложенной структуры директорий.
    Проходит по классам и подклассам, создавая уникальные метки для стратификации.
    
    Args:
        root_path: Путь к корневой директории с данными.
        
    Returns:
        all_files: Массив путей ко всем изображениям.
        all_labels: Массив меток подклассов для стратифицированного разбиения.
    """
    all_files = []
    # Метка для StratifiedKFold (уникальная для каждого подкласса)
    subclass_labels_for_split = []

    # Счетчик для уникальных ID подклассов
    subclass_id_counter = 0

    # Проходим по главным классам
    for class_name in os.listdir(root_path):
        class_path = os.path.join(root_path, class_name)
        if not os.path.isdir(class_path):
            continue

        # Проходим по подклассам
        for subclass_name in os.listdir(class_path):
            subclass_path = os.path.join(class_path, subclass_name)
            if not os.path.isdir(subclass_path):
                continue

            # Сбор всех изображений
            images = (
                glob(os.path.join(subclass_path, '*.jpg')) + 
                glob(os.path.join(subclass_path, '*.png')) + 
                glob(os.path.join(subclass_path, '*.jpeg'))
            )

            if len(images) == 0:
                continue

            # Добавляем пути
            all_files.extend(images)

            # Присваиваем уникальный ID подкласса
            subclass_labels_for_split.extend([subclass_id_counter] * len(images))

            subclass_id_counter += 1

    return np.array(all_files), np.array(subclass_labels_for_split)


def create_weighted_sampler(labels, class_weights):
    """
    Создаёт взвешенный сэмплер для балансировки классов при обучении.
    
    Args:
        labels: Список меток классов для каждого изображения.
        class_weights: Веса для каждого класса (torch tensor).
        
    Returns:
        WeightedRandomSampler: Сэмплер для DataLoader.
    """
    sample_weights = [class_weights[label].item() for label in labels]
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True
    )


def create_train_loader(dataset, batch_size, sampler=None, num_workers=0):
    """
    Создаёт DataLoader для обучения.
    
    Args:
        dataset: Dataset для обучения.
        batch_size: Размер батча.
        sampler: Сэмплер для DataLoader (например, WeightedRandomSampler).
        num_workers: Число воркеров для загрузки данных.
        
    Returns:
        DataLoader: Загрузчик данных для обучения.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False if num_workers == 0 else True,
        drop_last=True
    )


def create_val_loader(dataset, batch_size=8, num_workers=0):
    """
    Создаёт DataLoader для валидации.
    
    Args:
        dataset: Dataset для валидации.
        batch_size: Размер батча.
        num_workers: Число воркеров для загрузки данных.
        
    Returns:
        DataLoader: Загрузчик данных для валидации.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
