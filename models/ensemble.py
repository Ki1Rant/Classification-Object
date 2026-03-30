"""
Модуль для работы с ансамблем моделей.
Содержит функции для загрузки моделей, TTA и взвешенного усреднения предсказаний.
"""
import torch
import torch.nn.functional as F
import numpy as np


class EnsembleModel:
    """
    Класс для управления ансамблем моделей.
    Поддерживает загрузку нескольких моделей, TTA и взвешенное голосование.
    """
    
    def __init__(self, models, model_weights, device):
        """
        Инициализирует ансамбль моделей.
        
        Args:
            models: Список загруженных моделей.
            model_weights: Веса для каждой модели в ансамбле.
            device: Устройство для вычислений (cuda/cpu).
        """
        self.models = models
        self.model_weights = torch.tensor(model_weights, device=device, dtype=torch.float32)
        self.device = device
        
    def apply_tta(self, image):
        """
        Применяет Test-Time Augmentation к изображению.
        Создаёт 4 версии: оригинал, горизонтальный флип, вертикальный флип, оба флипа.
        
        Args:
            image: Тензор изображения [1, C, H, W].
            
        Returns:
            batch_tta: Батч из 4 аугментированных версий [4, C, H, W].
        """
        img_orig = image
        img_h = torch.flip(image, [3])      # Горизонтальный флип
        img_v = torch.flip(image, [2])      # Вертикальный флип
        img_hv = torch.flip(image, [2, 3])  # Оба флипа
        
        return torch.cat([img_orig, img_h, img_v, img_hv], dim=0)
    
    def predict(self, image):
        """
        Делает предсказание для изображения с использованием TTA и взвешенного усреднения.
        
        Args:
            image: Тензор изображения [1, C, H, W].
            
        Returns:
            pred_idx: Индекс предсказанного класса.
        """
        with torch.no_grad():
            # Применяем TTA
            batch_tta = self.apply_tta(image)
            
            # Собираем вероятности от всех моделей
            all_probs = []
            
            for model in self.models:
                model.eval()
                logits = model(batch_tta)
                probs = F.softmax(logits, dim=1)
                # Усредняем вероятности по 4 TTA версиям
                avg_prob = probs.mean(dim=0)
                all_probs.append(avg_prob)
            
            # Стек вероятностей от всех моделей
            stacked_probs = torch.stack(all_probs)
            
            # Взвешенное усреднение
            weights = self.model_weights.view(-1, 1)
            weighted_probs = (stacked_probs * weights).sum(dim=0)
            
            # Финальное предсказание
            pred_idx = weighted_probs.argmax().item()
            
        return pred_idx


def compute_ensemble_weights(f1_scores, power=4.0):
    """
    Вычисляет веса для ансамбля на основе F1-scores с использованием power weighting.
    
    Args:
        f1_scores: Массив F1-scores для каждой модели.
        power: Степень для взвешивания (чем выше, тем больше разница в весах).
        
    Returns:
        model_weights: Нормализованные веса для ансамбля.
    """
    model_weights = np.array(f1_scores) ** power
    model_weights = model_weights / model_weights.sum()
    return model_weights


def load_ensemble_models(model_configs, f1_scores_by_model, n_fold, checkpoints_dir, device):
    """
    Загружает все модели ансамбля из чекпоинтов.
    
    Args:
        model_configs: Конфигурация моделей (timm.create_model параметры).
        f1_scores_by_model: Словарь с F1-scores для каждой модели по фолдам.
        n_fold: Количество фолдов.
        checkpoints_dir: Директория с чекпоинтами.
        device: Устройство для загрузки.
        
    Returns:
        models: Список загруженных моделей.
        model_weights: Веса для каждой модели.
    """
    import timm
    
    models = []
    all_f1_scores = []
    
    for model_name in model_configs.keys():
        f1_list = f1_scores_by_model[model_name]
        
        for fold in range(n_fold):
            fold_score = f1_list[fold]
            checkpoint_path = f"{checkpoints_dir}/{model_name}_fold{fold+1}_best.pth"
            
            # Создаём модель и загружаем веса
            model = timm.create_model(
                model_name,
                pretrained=False,
                num_classes=model_configs[model_name].get('num_classes', 15)
            )
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            model.to(device)
            model.eval()
            
            models.append(model)
            all_f1_scores.append(fold_score)
    
    # Вычисляем веса ансамбля
    model_weights = compute_ensemble_weights(all_f1_scores)
    
    return models, model_weights
