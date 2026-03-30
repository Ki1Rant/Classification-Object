"""
Модуль с метриками и отчётами для оценки моделей.
Содержит функции для classification report и анализа ошибок.
"""
import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, f1_score


@torch.no_grad()
def sklearn_report(model, dataloader, device, idx2class):
    """
    Вычисляет classification report (precision, recall, F1) для модели.
    
    Args:
        model: Модель для оценки.
        dataloader: DataLoader с валидационными данными.
        device: Устройство для вычислений.
        idx2class: Словарь маппинга индексов в названия классов.
        
    Returns:
        f1_weighted: Взвешенный F1-score.
    """
    model.eval()
    
    all_preds = []
    all_targets = []
    
    for images, targets in tqdm(dataloader, desc="Evaluating"):
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().numpy()
        
        all_preds.extend(preds)
        all_targets.extend(targets.numpy())
    
    # Вывод classification report
    report = classification_report(
        all_targets,
        all_preds,
        target_names=[idx2class[i] for i in range(len(idx2class))]
    )
    print(report)
    
    # Вычисляем weighted F1-score
    f1_weighted = f1_score(all_targets, all_preds, average='weighted')
    
    return f1_weighted


@torch.no_grad()
def create_predictions_table(model, dataloader, device, idx2class):
    """
    Создаёт таблицу с предсказаниями модели и анализирует ошибки.
    
    Args:
        model: Модель для оценки.
        dataloader: DataLoader с данными.
        device: Устройство для вычислений.
        idx2class: Словарь маппинга индексов в названия классов.
        
    Returns:
        df: DataFrame с результатами предсказаний.
        errors: DataFrame с ошибками модели, отсортированными по уверенности.
    """
    model.eval()
    
    results = []
    
    for batch_idx, (images, true_labels) in enumerate(tqdm(dataloader, desc="Collecting predictions")):
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        pred_labels = probs.argmax(dim=1).cpu().numpy()
        max_probs = probs.max(dim=1)[0].cpu().numpy()
        
        # Получаем пути к изображениям
        if hasattr(dataloader.dataset, 'images_filepaths'):
            start_idx = batch_idx * dataloader.batch_size
            end_idx = start_idx + images.size(0)
            filepaths = dataloader.dataset.images_filepaths[start_idx:end_idx]
        else:
            filepaths = [f"batch_{batch_idx}_idx_{i}" for i in range(images.size(0))]
        
        for fp, true_lbl, pred_lbl, prob in zip(
            filepaths, 
            true_labels.cpu().numpy(), 
            pred_labels, 
            max_probs
        ):
            true_name = idx2class[true_lbl]
            pred_name = idx2class[pred_lbl]
            correct = true_lbl == pred_lbl
            
            results.append({
                'filepath': fp,
                'true_label': true_lbl,
                'true_class': true_name,
                'pred_label': pred_lbl,
                'pred_class': pred_name,
                'max_prob': round(float(prob), 4),
                'correct': correct
            })
    
    df = pd.DataFrame(results)
    
    # Сортируем по самым уверенным ошибкам
    errors = df[~df['correct']].sort_values('max_prob', ascending=False)
    print(f"Всего изображений: {len(df)}")
    print(f"Ошибок: {len(errors)} ({len(errors)/len(df):.2%})")
    
    return df, errors
