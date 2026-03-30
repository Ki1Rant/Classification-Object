"""
Модуль для загрузки и обработки изображений.
Содержит класс Dataset для работы с изображениями.
"""
import os
import cv2
import numpy as np
from torch.utils.data import Dataset


class MyDataset(Dataset):
    """
    Dataset для загрузки изображений с метками классов.
    Поддерживает трансформации через albumentations.
    """
    
    def __init__(self, images_filepaths, name2label, transform=None):
        """
        Инициализирует датасет.
        
        Args:
            images_filepaths: Список путей к изображениям.
            name2label: Словарь маппинга названий классов в индексы.
            transform: Трансформации albumentations для аугментации.
        """
        self.images_filepaths = images_filepaths
        self.transform = transform
        self.name2label = name2label

        # Извлекаем метки из путей к файлам
        self.labels = [
            name2label[os.path.normpath(p).split(os.sep)[-3]] 
            for p in images_filepaths
        ]
        
    def __len__(self):
        """Возвращает количество изображений в датасете."""
        return len(self.images_filepaths)

    def __getitem__(self, idx):
        """
        Загружает и обрабатывает изображение по индексу.
        
        Args:
            idx: Индекс изображения.
            
        Returns:
            image: Тензор изображения после трансформаций.
            label: Индекс класса изображения.
        """
        image_filepath = self.images_filepaths[idx]
        
        # Загрузка изображения через cv2 для поддержки кириллических путей
        image = cv2.imdecode(
            np.fromfile(image_filepath, dtype=np.uint8), 
            cv2.IMREAD_UNCHANGED
        )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Получение метки класса
        label = self.name2label[os.path.normpath(image_filepath).split(os.sep)[-3]]
        label = self.labels[idx]
        
        # Применение трансформаций
        if self.transform is not None:
            image = self.transform(image=image)['image']
            
        return image, label
