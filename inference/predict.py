"""
Модуль для генерации предсказаний на тестовых данных.
Содержит функции для загрузки изображений и создания submission файла.
"""
import os
import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm


def load_test_image(image_path, transform):
    """
    Загружает и обрабатывает тестовое изображение.
    
    Args:
        image_path: Путь к файлу изображения.
        transform: Трансформации для предобработки.
        
    Returns:
        image: Тензор изображения после трансформаций.
    """
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    if transform is not None:
        image = transform(image=image)['image']
    
    return image


def predict_on_submission(
    models,
    model_weights,
    submission_path,
    test_images_dir,
    output_path,
    transform,
    device,
    idx2class=None
):
    """
    Генерирует предсказания для всех изображений из submission файла.
    Использует ансамбль моделей с TTA и взвешенным голосованием.
    
    Args:
        models: Список моделей ансамбля.
        model_weights: Веса для каждой модели.
        submission_path: Путь к файлу sample_submission.csv.
        test_images_dir: Директория с тестовыми изображениями.
        output_path: Путь для сохранения итогового submission.
        transform: Трансформации для предобработки.
        device: Устройство для вычислений.
        idx2class: Словарь маппинга индексов в классы (опционально).
        
    Returns:
        submission_df: DataFrame с предсказаниями.
    """
    submission = pd.read_csv(submission_path)
    final_predictions = []
    
    # Конвертируем веса в tensor
    weights_tensor = torch.tensor(model_weights, device=device, dtype=torch.float32).view(-1, 1)
    
    with torch.no_grad():
        for image_id in tqdm(submission["image_id"], desc="Predicting"):
            image_path = os.path.join(test_images_dir, image_id)
            
            # Загрузка изображения
            image = load_test_image(image_path, transform)
            image = image.to(device).unsqueeze(0)
            
            # Применяем TTA: оригинал, горизонтальный флип, вертикальный флип, оба флипа
            img_orig = image
            img_h = torch.flip(image, [3])
            img_v = torch.flip(image, [2])
            img_hv = torch.flip(image, [2, 3])
            
            batch_tta = torch.cat([img_orig, img_h, img_v, img_hv], dim=0)
            
            # Собираем вероятности от всех моделей
            all_probs = []
            
            for model in models:
                logits = model(batch_tta)
                probs = torch.nn.functional.softmax(logits, dim=1)
                # Усредняем по 4 TTA версиям
                avg_prob = probs.mean(dim=0)
                all_probs.append(avg_prob)
            
            # Стек вероятностей и взвешенное усреднение
            stacked_probs = torch.stack(all_probs)
            weighted_probs = (stacked_probs * weights_tensor).sum(dim=0)
            
            # Финальное предсказание
            pred_idx = weighted_probs.argmax().item()
            final_predictions.append(pred_idx)
    
    # Сохранение результатов
    submission["label"] = final_predictions
    submission.to_csv(output_path, index=False)
    print(f"Файл сохранен: {output_path}")
    
    return submission
