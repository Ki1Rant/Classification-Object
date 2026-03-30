"""
Основной скрипт для генерации предсказаний на тестовых данных.
Загружает обученные модели ансамбля и создаёт submission файл.

Пример использования:
    python predict.py
"""
import torch
import numpy as np

from configs.config import (
    DEVICE, NUM_CLASSES,
    SUBMISSION_PATH, OUTPUT_SUBMISSION_PATH, TEST_IMAGES_DIR,
    CHECKPOINTS_DIR, CLASS_TO_IDX, set_seed
)
from configs.model_hyperparams import MODEL_HYPERPARAMS, ENSEMBLE_POWER

from data.transforms import get_val_transforms

from models.create_model import create_model

from inference.predict import predict_on_submission


def load_ensemble_models(f1_scores_by_model, n_fold, checkpoints_dir, device):
    """
    Загружает все модели ансамбля из чекпоинтов.
    
    Args:
        f1_scores_by_model: Словарь с F1-scores для каждой модели по фолдам.
        n_fold: Количество фолдов.
        checkpoints_dir: Директория с чекпоинтами.
        device: Устройство для загрузки.
        
    Returns:
        models: Список загруженных моделей.
        model_weights: Веса для каждой модели.
    """
    models = []
    all_f1_scores = []
    
    print("Загрузка моделей для ансамбля...")
    
    for model_name in MODEL_HYPERPARAMS.keys():
        f1_list = f1_scores_by_model[model_name]
        
        for fold in range(n_fold):
            fold_score = f1_list[fold]
            checkpoint_path = f"{checkpoints_dir}/{model_name}_fold{fold+1}_best.pth"
            
            # Создание модели и загрузка весов
            model = create_model(
                model_name,
                num_classes=NUM_CLASSES,
                pretrained=False
            )
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            model.to(device)
            model.eval()
            
            models.append(model)
            all_f1_scores.append(fold_score)
            
            print(f"Загружена: {model_name} | Fold {fold+1} | F1={fold_score:.4f}")
    
    # Вычисление весов ансамбля с power weighting
    model_weights = np.array(all_f1_scores) ** ENSEMBLE_POWER
    model_weights = model_weights / model_weights.sum()
    
    print(f"\nВсего моделей: {len(models)}")
    print(f"Применен Power Weighting (p={ENSEMBLE_POWER}).")
    print(f"Мин. вес: {model_weights.min():.4f} | Макс. вес: {model_weights.max():.4f}")
    print("Готов к предсказанию...\n")
    
    return models, model_weights


def main():
    """Основная функция для запуска инференса."""
    # Установка seed
    set_seed()
    
    print(f"Используемое устройство: {DEVICE}")
    
    # Получение F1-scores (в реальном проекте можно загрузить из файла)
    # Здесь предполагается, что вы сохранили эти данные после обучения
    # Для примера создадим заглушку - замените на реальные данные
    f1_scores_by_model = {
        "regnety_040": [0.9684, 0.9679, 0.9668, 0.9666, 0.9593],
        "maxvit_tiny_tf_224": [0.9705, 0.9745, 0.9761, 0.9746, 0.9705],
        "swin_tiny_patch4_window7_224": [0.9694, 0.9755, 0.9730, 0.9445, 0.9665],
        "deit3_small_patch16_224": [0.9678, 0.9740, 0.9700, 0.9720, 0.9649],
        "tf_efficientnetv2_s": [0.9699, 0.9739, 0.9673, 0.9705, 0.9649]
    }
    
    # Загрузка моделей ансамбля
    models, model_weights = load_ensemble_models(
        f1_scores_by_model,
        n_fold=5,
        checkpoints_dir=CHECKPOINTS_DIR,
        device=DEVICE
    )
    
    # Получение трансформаций для валидации
    val_transforms = get_val_transforms()
    
    # Генерация предсказаний
    submission_df = predict_on_submission(
        models=models,
        model_weights=model_weights,
        submission_path=SUBMISSION_PATH,
        test_images_dir=TEST_IMAGES_DIR,
        output_path=OUTPUT_SUBMISSION_PATH,
        transform=val_transforms,
        device=DEVICE
    )
    
    # Вывод первых строк
    print("\nПервые строки submission файла:")
    print(submission_df.head())


if __name__ == "__main__":
    main()
