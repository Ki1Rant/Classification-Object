"""
Модуль с функциями потерь для обучения моделей.
Содержит SoftFocalLoss для работы с дисбалансом классов.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftFocalLoss(nn.Module):
    """
    Soft Focal Loss для обучения с дисбалансом классов.
    Комбинирует фокальный лосс с взвешиванием классов.
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Инициализирует SoftFocalLoss.
        
        Args:
            alpha: Веса для каждого класса (tensor).
            gamma: Параметр фокусировки на сложных примерах.
            reduction: Метод редукции ('mean', 'sum', 'none').
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, logits, targets):
        """
        Вычисляет значение функции потерь.
        
        Args:
            logits: Предсказания модели (логиты).
            targets: Истинные метки классов.
            
        Returns:
            loss: Значение функции потерь.
        """
        # Применяем softmax для получения вероятностей
        probs = F.softmax(logits, dim=1)
        
        # One-hot encoding для targets
        targets_one_hot = F.one_hot(targets, num_classes=logits.size(1)).float()
        
        # Вычисляем cross-entropy
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        
        # Вычисляем фокальный вес: (1 - p_t)^gamma
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma
        
        # Применяем веса классов если заданы
        if self.alpha is not None:
            class_weights = self.alpha[targets]
            focal_weight = focal_weight * class_weights
        
        loss = focal_weight * ce_loss
        
        # Редукция
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        
        return loss
