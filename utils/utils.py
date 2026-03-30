"""
Вспомогательные утилиты для проекта.
Содержит функции для установки seed, работы с весами классов и др.
"""
import torch
import numpy as np
from collections import Counter


def set_seed(seed=9999):
    """
    Устанавливает seed для всех генераторов случайных чисел.
    Обеспечивает воспроизводимость экспериментов.
    
    Args:
        seed: Значение seed для установки.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def compute_class_weights(labels, num_classes):
    """
    Вычисляет веса для балансировки классов.
    Классы с меньшим количеством примеров получают больший вес.
    
    Args:
        labels: Список меток классов.
        num_classes: Количество уникальных классов.
        
    Returns:
        class_weights: Tensor с весами для каждого класса.
    """
    class_counts = Counter(labels)
    weights = []
    for i in range(num_classes):
        count = class_counts.get(i, 1)
        weights.append(1.0 / count)
    
    # Нормализуем веса
    weights = np.array(weights)
    weights = weights / weights.sum() * num_classes
    
    return torch.tensor(weights, dtype=torch.float32)


def save_submission(submission_df, output_path):
    """
    Сохраняет DataFrame с предсказаниями в CSV файл.
    
    Args:
        submission_df: DataFrame с колонками image_id и label.
        output_path: Путь для сохранения файла.
    """
    submission_df.to_csv(output_path, index=False)
    print(f"Файл сохранен: {output_path}")
