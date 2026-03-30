"""
Модуль для создания моделей классификации изображений.
Использует библиотеку timm (PyTorch Image Models).
"""
import timm


def create_model(model_name, num_classes, pretrained=True, drop_path_rate=0.0):
    """
    Создаёт модель классификации изображений через timm.
    
    Args:
        model_name: Название архитектуры модели (например, 'regnety_040').
        num_classes: Количество классов для классификации.
        pretrained: Использовать ли предобученные веса.
        drop_path_rate: Вероятность drop path для стохастической глубины.
        
    Returns:
        nn.Module: Созданная модель PyTorch.
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate
    )
    return model


def load_model_weights(model, checkpoint_path, device):
    """
    Загружает веса модели из чекпоинта.
    
    Args:
        model: Модель для загрузки весов.
        checkpoint_path: Путь к файлу чекпоинта.
        device: Устройство для загрузки (cuda/cpu).
        
    Returns:
        nn.Module: Модель с загруженными весами.
    """
    import torch
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model
