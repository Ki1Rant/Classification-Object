"""
Модуль для обучения моделей.
Содержит основной цикл обучения с поддержкой mixup, early stopping и сохранением чекпоинтов.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from timm.data.mixup import mixup_batch
from sklearn.metrics import f1_score


def train_epoch(
    model,
    dataloader,
    loss_fn,
    optimizer,
    device,
    mixup_alpha=0.4,
    label_smoothing=0.0
):
    """
    Выполняет одну эпоху обучения модели.
    
    Args:
        model: Модель для обучения.
        dataloader: DataLoader с обучающими данными.
        loss_fn: Функция потерь.
        optimizer: Оптимизатор.
        device: Устройство для вычислений.
        mixup_alpha: Параметр аугментации mixup.
        label_smoothing: Параметр сглаживания меток.
        
    Returns:
        avg_loss: Средняя потеря за эпоху.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for images, labels in tqdm(dataloader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)
        
        # Применяем mixup аугментацию
        if mixup_alpha > 0:
            images, labels = mixup_batch(images, labels, alpha=mixup_alpha)
        
        optimizer.zero_grad()
        logits = model(images)
        
        # Вычисляем потерю с label smoothing
        if label_smoothing > 0:
            loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
        else:
            loss = loss_fn(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


@torch.no_grad()
def validate_epoch(model, dataloader, loss_fn, device):
    """
    Выполняет одну эпоху валидации модели.
    
    Args:
        model: Модель для валидации.
        dataloader: DataLoader с валидационными данными.
        loss_fn: Функция потерь.
        device: Устройство для вычислений.
        
    Returns:
        avg_loss: Средняя потеря за эпоху.
        accuracy: Точность классификации.
        f1_weighted: Взвешенный F1-score.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds = []
    all_targets = []
    
    for images, labels in tqdm(dataloader, desc="Validating"):
        images = images.to(device)
        labels = labels.to(device)
        
        logits = model(images)
        loss = loss_fn(logits, labels)
        
        total_loss += loss.item()
        num_batches += 1
        
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / num_batches
    accuracy = sum(p == t for p, t in zip(all_preds, all_targets)) / len(all_targets)
    f1_weighted = f1_score(all_targets, all_preds, average='weighted')
    
    return avg_loss, accuracy, f1_weighted


def train(
    model,
    train_loss_fn,
    val_loss_fn,
    optimizer,
    train_loader,
    val_loader,
    device,
    model_name,
    fold_idx,
    n_epoch,
    patience,
    lr_eta,
    mixup_alpha=0.4,
    label_smoothing=0.0,
    checkpoints_dir='checkpoints',
    writer=None
):
    """
    Полный цикл обучения модели с early stopping и сохранением лучшей модели.
    
    Args:
        model: Модель для обучения.
        train_loss_fn: Функция потерь для обучения.
        val_loss_fn: Функция потерь для валидации.
        optimizer: Оптимизатор.
        train_loader: DataLoader для обучения.
        val_loader: DataLoader для валидации.
        device: Устройство для вычислений.
        model_name: Название модели для сохранения.
        fold_idx: Индекс фолда кросс-валидации.
        n_epoch: Количество эпох обучения.
        patience: Число эпох до ранней остановки.
        lr_eta: Минимальный learning rate для остановки.
        mixup_alpha: Параметр mixup аугментации.
        label_smoothing: Параметр сглаживания меток.
        checkpoints_dir: Директория для сохранения чекпоинтов.
        writer: TensorBoard SummaryWriter для логирования.
        
    Returns:
        model: Обученная модель.
    """
    best_f1 = 0.0
    patience_counter = 0
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, verbose=True
    )
    
    for epoch in range(n_epoch):
        # Обучение
        train_loss = train_epoch(
            model, train_loader, train_loss_fn, optimizer, device,
            mixup_alpha=mixup_alpha, label_smoothing=label_smoothing
        )
        
        # Валидация
        val_loss, val_acc, val_f1 = validate_epoch(model, val_loader, val_loss_fn, device)
        
        # Логирование в TensorBoard
        if writer is not None:
            global_step = epoch + fold_idx * n_epoch
            writer.add_scalar(f'{model_name}/train_loss', train_loss, global_step)
            writer.add_scalar(f'{model_name}/val_loss', val_loss, global_step)
            writer.add_scalar(f'{model_name}/val_acc', val_acc, global_step)
            writer.add_scalar(f'{model_name}/val_f1', val_f1, global_step)
        
        print(f"Epoch {epoch+1}/{n_epoch} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_f1_weighted={val_f1:.4f}")
        
        # Обновление learning rate
        scheduler.step(val_f1)
        
        # Проверка на лучшую модель
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            
            # Сохранение лучшей модели
            checkpoint_path = f"{checkpoints_dir}/{model_name}_fold{fold_idx+1}_best.pth"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"    >>> Новая лучшая модель! F1 = {val_f1:.4f} (эпоха {epoch+1}) → сохранено")
        else:
            patience_counter += 1
            print(f"    Нет улучшения F1 ({patience_counter}/{patience})")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Ранняя остановка на эпохе {epoch+1}")
            break
        
        # Проверка минимального LR
        if optimizer.param_groups[0]['lr'] < lr_eta:
            print(f"Learning rate слишком мал ({optimizer.param_groups[0]['lr'] < lr_eta}), остановка")
            break
    
    print(f"Фолд {fold_idx+1} завершён. Лучшая F1 = {best_f1:.4f}")
    
    # Загрузка лучшей модели
    best_checkpoint = f"{checkpoints_dir}/{model_name}_fold{fold_idx+1}_best.pth"
    model.load_state_dict(torch.load(best_checkpoint, map_location=device))
    
    return model
