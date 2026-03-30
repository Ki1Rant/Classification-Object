"""
Гиперпараметры для каждой модели ансамбля.
Содержит learning rate, weight decay, patience и другие параметры.
"""

# Гиперпараметры для каждой модели
# Каждая модель имеет свои оптимальные параметры для обучения
MODEL_HYPERPARAMS = {
    "regnety_040": {
        "lr": 2.5e-4,             # Learning rate
        "weight_decay": 0.015,    # Коэффициент регуляризации L2
        "patience": 5,            # Число эпох до ранней остановки
        "mixup_alpha": 0.4,       # Параметр аугментации mixup
        "label_smoothing": 0.10,  # Сглаживание меток для регуляризации
        "drop_path_rate": 0.05    # Вероятность drop path для стохастической глубины
    },
    "maxvit_tiny_tf_224": {
        "lr": 1.5e-4,
        "weight_decay": 0.05,
        "patience": 5,
        "mixup_alpha": 0.4,
        "label_smoothing": 0.10,
        "drop_path_rate": 0.15
    },
    "swin_tiny_patch4_window7_224": {
        "lr": 1.0e-4,
        "weight_decay": 0.02,
        "patience": 5,
        "mixup_alpha": 0.4,
        "label_smoothing": 0.10,
        "drop_path_rate": 0.2
    },
    "deit3_small_patch16_224": {
        "lr": 1.0e-4,
        "weight_decay": 0.025,
        "patience": 5,
        "mixup_alpha": 0.4,
        "label_smoothing": 0.10,
        "drop_path_rate": 0.1
    },
    "tf_efficientnetv2_s": {
        "lr": 2.5e-4,
        "weight_decay": 0.02,
        "patience": 5,
        "mixup_alpha": 0.4,
        "label_smoothing": 0.10,
        "drop_path_rate": 0.15
    }
}

# Степень взвешивания для ансамбля (power weighting)
ENSEMBLE_POWER = 4.0
