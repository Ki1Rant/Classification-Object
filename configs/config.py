"""
Конфигурация проекта: пути, параметры, маппинг классов.
"""
import os
import random
import torch
import numpy as np

# Сид для воспроизводимости результатов
SEED = 9999

# Установка всех сидов для воспроизводимости
def set_seed(seed=SEED):
    """Устанавливает seed для random, numpy и torch для воспроизводимости экспериментов."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

# Маппинг названий классов в индексы
CLASS_TO_IDX = {
    "Апельсин": 0,
    "Бананы": 1,
    "Груши": 2, 
    "Кабачки": 3, 
    "Капуста": 4, 
    "Картофель": 5, 
    "Киви": 6, 
    "Лимон": 7, 
    "Лук": 8, 
    "Мандарины": 9, 
    "Морковь": 10, 
    "Огурцы": 11, 
    "Томаты": 12, 
    "Яблоки зелёные": 13, 
    "Яблоки красные": 14
}

# Обратный маппинг: индексы в названия классов
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

# Количество классов
NUM_CLASSES = len(CLASS_TO_IDX)

# Пути к данным
DATASET_PATH = 'train/train'
TEST_IMAGES_DIR = 'test_images/test_images'
SUBMISSION_PATH = 'sample_submission.csv'
OUTPUT_SUBMISSION_PATH = 'submission.csv'

# Пути для сохранения
CHECKPOINTS_DIR = 'checkpoints'
LOGS_DIR = 'logs'
CONFIDENT_ERRORS_DIR = 'confident_errors'

# Создание директорий
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(CONFIDENT_ERRORS_DIR, exist_ok=True)

# Устройство для вычислений
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Параметры обучения
N_FOLD = 5
EPOCHS = 25
BATCH_SIZE = 32
LR_ETA = 1e-6

# Параметры для Mixup и label smoothing
MIXUP_ALPHA = 0.4
LABEL_SMOOTHING = 0.10
