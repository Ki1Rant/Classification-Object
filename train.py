"""
Основной скрипт для обучения ансамбля моделей.
Запускает 5-фолдовую кросс-валидацию для всех моделей.

Пример использования:
    python train.py
"""
import os
import torch
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import StratifiedKFold

from configs.config import (
    SEED, DATASET_PATH, NUM_CLASSES, DEVICE,
    N_FOLD, EPOCHS, BATCH_SIZE, LR_ETA,
    CHECKPOINTS_DIR, CONFIDENT_ERRORS_DIR,
    CLASS_TO_IDX, set_seed
)
from configs.model_hyperparams import MODEL_HYPERPARAMS

from data.dataset import MyDataset
from data.transforms import get_train_transforms, get_val_transforms
from data.data_loader import collect_subclass_data, create_weighted_sampler, create_train_loader, create_val_loader

from models.create_model import create_model

from training.train import train
from training.loss_functions import SoftFocalLoss
from training.metrics import sklearn_report, create_predictions_table

from utils.utils import compute_class_weights


def main():
    """Основная функция для запуска обучения ансамбля."""
    # Установка seed для воспроизводимости
    set_seed(SEED)
    
    print(f"Используемое устройство: {DEVICE}")
    print(f"Количество классов: {NUM_CLASSES}")
    print(f"Количество фолдов: {N_FOLD}")
    
    # Сбор данных
    print("\nСбор данных...")
    all_files, all_labels = collect_subclass_data(DATASET_PATH)
    print(f"Найдено изображений: {len(all_files)}")
    
    # Создание трансформаций
    train_transforms = get_train_transforms()
    val_transforms = get_val_transforms()
    
    # Вычисление весов классов
    class_weights = compute_class_weights(all_labels, NUM_CLASSES).to(DEVICE)
    
    # Инициализация кросс-валидации
    skf = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=SEED)
    
    # Функции потерь
    val_loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.0)
    train_loss_fn = SoftFocalLoss(alpha=class_weights, gamma=2.0)
    
    # TensorBoard writer
    writer = SummaryWriter("logs")
    
    # Словарь для хранения F1-scores по моделям
    f1_scores_by_model = {name: [] for name in MODEL_HYPERPARAMS.keys()}
    
    # Кросс-валидация по фолдам
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(all_files, all_labels)):
        print(f"\n{'='*80}")
        print(f"Запуск фолда {fold_idx + 1}/{N_FOLD}")
        print(f"{'='*80}\n")
        
        # Разбиение на train/val
        train_files = all_files[train_idx]
        val_files = all_files[val_idx]
        
        # Создание датасетов
        train_dataset = MyDataset(train_files, CLASS_TO_IDX, transform=train_transforms)
        val_dataset = MyDataset(val_files, CLASS_TO_IDX, transform=val_transforms)
        
        # Создание сэмплера для балансировки
        sampler = create_weighted_sampler(train_dataset.labels, class_weights)
        
        # Создание DataLoader
        train_loader = create_train_loader(train_dataset, BATCH_SIZE, sampler=sampler)
        val_loader = create_val_loader(val_dataset, batch_size=8)
        
        # Обучение каждой модели
        for model_name, params in MODEL_HYPERPARAMS.items():
            print(f"\n→ Обучаем модель: {model_name} | Фолд {fold_idx+1}/{N_FOLD}")
            
            # Создание модели
            model = create_model(
                model_name,
                num_classes=NUM_CLASSES,
                pretrained=True,
                drop_path_rate=params["drop_path_rate"]
            )
            model.to(DEVICE)
            
            # Оптимизатор
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=params["lr"],
                weight_decay=params["weight_decay"]
            )
            
            # Обучение
            model = train(
                model=model,
                train_loss_fn=train_loss_fn,
                val_loss_fn=val_loss_fn,
                optimizer=optimizer,
                train_loader=train_loader,
                val_loader=val_loader,
                device=DEVICE,
                model_name=model_name,
                fold_idx=fold_idx,
                n_epoch=EPOCHS,
                patience=params["patience"],
                lr_eta=LR_ETA,
                mixup_alpha=params["mixup_alpha"],
                label_smoothing=params["label_smoothing"],
                checkpoints_dir=CHECKPOINTS_DIR,
                writer=writer
            )
            
            # Оценка модели
            print("\nОценка модели...")
            f1 = sklearn_report(
                model,
                val_loader,
                DEVICE,
                idx2class={v: k for k, v in CLASS_TO_IDX.items()}
            )
            f1_scores_by_model[model_name].append(f1)
            
            # Анализ ошибок
            val_df, val_errors = create_predictions_table(
                model,
                val_loader,
                DEVICE,
                idx2class={v: k for k, v in CLASS_TO_IDX.items()}
            )
            val_errors.to_csv(
                f"{CONFIDENT_ERRORS_DIR}/most_confident_errors_{model_name}_fold{fold_idx+1}.csv",
                index=False
            )
            
            # Очистка памяти
            del model, optimizer
            torch.cuda.empty_cache()
        
        # Очистка после фолда
        del train_loader, val_loader
        torch.cuda.empty_cache()
    
    # Вывод итоговых результатов
    print("\n" + "="*80)
    print("Итоговые результаты по моделям:")
    print("="*80)
    for model_name, scores in f1_scores_by_model.items():
        mean_f1 = sum(scores) / len(scores)
        print(f"{model_name}: F1 = {mean_f1:.4f} ± {torch.std(torch.tensor(scores)):.4f}")
    
    writer.close()
    print("\nОбучение завершено!")


if __name__ == "__main__":
    main()
