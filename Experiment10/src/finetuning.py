
from pathlib import Path
import sys
current_dir = Path(__file__).parent.parent.parent# Go up to RotationContrastive root
print(current_dir)
sys.path.append(str(current_dir))

from Experiment10.dataloaders.RotationOnTheFly import EpochRotatedDatasetSupervisedOnTheFly_MAEOurs,EpochRotatedDatasetSupervisedOnTheFly_MAEOurs_Views
# Add parent directories to path for imports
import torch.nn.functional as F
import itertools
import argparse
from Experiment10.dataloaders.PAMAP2 import PAMAP2
from Experiment10.dataloaders.dataset_obtain import GetDataset, sampling_function_per_class
from Experiment10.models.VQVAE1 import VQVAEEncoderForMaskCAE, VQVAEQuat, MaskCAE_VQVAE, VQVAEDecoderForMaskCAE,HARMaskCAE_LinearProbe,MaskCAE_Quat,SiamMaskCAE_views_Gramm,HARMaskCAEClass
from Experiment10.utils.training_baseline import train_one_epoch_MAEOurs_Multiple, eval_one_epoch_MAEOurs_Multiple
from Experiment10.utils.reproducibility import set_seed
from Experiment10.dataloaders.dataset_obtain import get_dataset,GetLOSOsplit
from Experiment10.utils.OrientationScenarios import OrientationScenarios, DatasetWrapper
import torch
import torch.nn as nn
import torch.optim as optim
import os
import pickle
import hashlib
import json
from torch.utils.tensorboard import SummaryWriter
try:
    import psutil
    import GPUtil
    SYSTEM_MONITORING_AVAILABLE = True
except ImportError:
    SYSTEM_MONITORING_AVAILABLE = False
from sklearn.metrics import accuracy_score, f1_score
from timm.optim import Lamb

def parse_arguments():
    parser = argparse.ArgumentParser(description="Run baseline experiments without data augmentation.")
    parser.add_argument('--data_path', type=str, required=True, help='Path to the dataset.')
    parser.add_argument('--dataset_name', type=str, default='PAMAP2', help='Name of the dataset to use.')
    parser.add_argument('--body_position', type=str, default='right_wrist', help='Body position/sensor to use.')
    parser.add_argument('--body_position_1', type=str, default='right_wrist', help='Body position/sensor to use.')
    parser.add_argument('--train_experiment', type=str, default='none', help='Type of training experiment ("random_walk", "non_smooth_rotation").')
    parser.add_argument('--probability', type=float, default=1.0, help='Probability of applying augmentation.')
    parser.add_argument('--rotation_view', type=int, default=1, help='Number of rotated views to generate.')
    parser.add_argument('--max_angle_deg', type=float, default=30.0)
    parser.add_argument('--max_angle_augmentation', type=float, default=180.0, help='Comma-separated max angles for evaluation.')
    parser.add_argument('--cv_fold', type=int, default=0, help='Cross-validation fold index.')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate for optimizer.')
    parser.add_argument('--device', type=str, default='cuda:1', help='Device to use for training (e.g., "cuda" or "cpu").')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save the results.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
    parser.add_argument('--weight_decay', type=float, default=0.00001, help='Weight decay for optimizer.')
    parser.add_argument('--early_stopping', type=int, default=10, help='Early stopping patience.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loading.')
    parser.add_argument('--tao', type = int, default=100)
    parser.add_argument('--deterministic', action='store_true', help='Enable deterministic behavior for reproducibility.')
    parser.add_argument('--classifier_type', type=str, default='Linear', help='Classifier to measure the ssl performance')
    parser.add_argument('--freeze_backbone', action='store_true', help='Freeze the backbone')
    parser.add_argument('--samples_per_class', type=int, required = True, help = "The number of samples per class")


    return parser.parse_args()

def test_ds_experiment(dataset_wrapper: DatasetWrapper, test_experiment: str, args: argparse) -> DatasetWrapper:
    scenario = OrientationScenarios(wrapper=dataset_wrapper, sensor_name= args.body_position_1)
    if test_experiment == 'none':
        return scenario.original_dataset(split='test')
    else:
        if test_experiment == 'random_walk':
            return scenario.piecewise_smooth_per_sequence_rotation(split='test', tao=args.tao, probability=args.probability, max_step_deg=args.max_angle_deg)
        elif test_experiment == 'non_smooth_rotation':
            return scenario.piecewise_non_smooth_per_sequence_rotation(split='test', tao=args.tao, probability=args.probability, max_angle_deg=args.max_angle_deg)
        else:
            raise ValueError(f"Unknown test_experiment: {test_experiment}")
        
def train_ds_experiment(dataset_wrapper: DatasetWrapper, train_experiment: str, args: argparse) -> DatasetWrapper:
    scenario = OrientationScenarios(wrapper=dataset_wrapper, sensor_name= args.body_position_1)
    if train_experiment == 'none':
        return scenario.original_dataset(split='train')
    else:
        if train_experiment == 'random_walk':
            return scenario.piecewise_smooth_per_sequence_rotation(split='train', tao=args.tao, probability=args.probability, max_step_deg=args.max_angle_augmentation)
        elif train_experiment == 'non_smooth_rotation':
            return scenario.piecewise_non_smooth_per_sequence_rotation(split='train', tao=args.tao, probability=args.probability, max_angle_deg=args.max_angle_augmentation)
        else:
            raise ValueError(f"Unknown train_experiment: {train_experiment}")
        



def training_loop(model, train_loader, val_loader, criterion, optimizer, device, epochs, output_path, args):


    best_val_loss = float('inf')
    best_epoch = -1
    best_val_metrics = None
    history = {'epoch': [], 'train_loss': [], 'train_recon_loss': [], 'train_quat_loss': [], 'train_dis_loss': [],
               'val_loss': [], 'val_recon_loss': [], 'val_quat_loss': [], 'val_dis_loss': []}
    patience = args.early_stopping  # Early stopping patience
    epochs_since_improvement = 0

    # TensorBoard writer with comprehensive logging:
    # - Model architecture and parameter counts
    # - Per-batch and per-epoch loss tracking (total, reconstruction, quaternion, disentanglement)
    # - Gradient norms and explosion detection
    # - Learning rate scheduling
    # - Parameter histograms and statistics
    # - Training stability metrics (loss changes, overfitting indicators)
    # - System resource monitoring (CPU, memory, GPU)
    tb_logdir = str(output_path / 'tensorboard')
    writer = SummaryWriter(log_dir=tb_logdir)
    print(f"TensorBoard logging to: {tb_logdir}")
    
    # Log model architecture and parameter counts
    param_counts, total_params = param_count_by_module(model)
    print(f"Model parameter counts by module: {param_counts}")
    print(f"Total trainable parameters: {total_params:,}")
    
    # Log parameter counts to TensorBoard
    for module_name, count in param_counts.items():
        writer.add_scalar(f'model_info/params_{module_name}', count, 0)
    writer.add_scalar('model_info/total_params', total_params, 0)
    
    # Log model architecture as text
    model_summary = str(model)
    writer.add_text('model_architecture', model_summary, 0)

    # Move model to device once
    model.to(device)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )

    for epoch in range(epochs):
        global_step = epoch * len(train_loader)
        
        train_metrics = train_one_epoch_MAEOurs_Multiple(model, train_loader, optimizer, criterion, device, args, writer, global_step)
        val_metrics   = eval_one_epoch_MAEOurs_Multiple(model, val_loader, device, args, writer, global_step)

        scheduler.step(val_metrics['loss'])

        history['epoch'].append(epoch + 1)
        for key in history.keys():
            if key == 'epoch':
                continue
            if key in train_metrics:
                history[key].append(train_metrics[key])
            elif key in val_metrics:
                history[key].append(val_metrics[key])

        # Build print statement dynamically
        print_parts = [f"Epoch {epoch+1}/{epochs}"]
        print_parts.append(f"Train Loss: {train_metrics['loss']:.4f}")
        print_parts.append(f"Val Loss: {val_metrics['loss']:.4f}")
        
        if 'recon_loss' in train_metrics:
            print_parts.append(f"Train Recon: {train_metrics['recon_loss']:.4f}")
        if 'recon_loss' in val_metrics:
            print_parts.append(f"Val Recon: {val_metrics['recon_loss']:.4f}")
        if 'siamese_loss' in train_metrics:
            print_parts.append(f"Train Siamese: {train_metrics['siamese_loss']:.4f}")
        if 'siamese_loss' in val_metrics:
            print_parts.append(f"Val Siamese: {val_metrics['siamese_loss']:.4f}")
            
        print(" - ".join(print_parts))

        # Log all train and validation losses to TensorBoard
        for k, v in train_metrics.items():
            if k != 'num_batches':  # Skip non-loss metrics
                writer.add_scalar(f'train/{k}', v, epoch)
        for k, v in val_metrics.items():
            if k != 'num_batches':  # Skip non-loss metrics
                writer.add_scalar(f'val/{k}', v, epoch)
        
        # Log scheduler learning rate
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('train/learning_rate_epoch', current_lr, epoch)
        
        # Log training stability metrics
        if epoch > 0:
            # Loss improvement rate
            prev_train_loss = history['train_loss'][-2] if len(history['train_loss']) >= 2 else train_metrics['loss']
            prev_val_loss = history['val_loss'][-2] if len(history['val_loss']) >= 2 else val_metrics['loss']
            
            train_loss_change = (train_metrics['loss'] - prev_train_loss) / (abs(prev_train_loss) + 1e-8)
            val_loss_change = (val_metrics['loss'] - prev_val_loss) / (abs(prev_val_loss) + 1e-8)
            
            writer.add_scalar('stability/train_loss_change_rate', train_loss_change, epoch)
            writer.add_scalar('stability/val_loss_change_rate', val_loss_change, epoch)
            
            # Overfitting indicator (train vs validation gap)
            loss_gap = val_metrics['loss'] - train_metrics['loss']
            writer.add_scalar('stability/train_val_gap', loss_gap, epoch)
            
            # Training smoothness (second derivative approximation)
            if len(history['train_loss']) >= 3:
                recent_losses = history['train_loss'][-3:]
                loss_acceleration = recent_losses[-1] - 2*recent_losses[-2] + recent_losses[-3]
                writer.add_scalar('stability/loss_acceleration', loss_acceleration, epoch)
        
        # Log system resource usage if available
        if SYSTEM_MONITORING_AVAILABLE:
            try:
                # CPU and Memory usage
                cpu_percent = psutil.cpu_percent()
                memory = psutil.virtual_memory()
                writer.add_scalar('system/cpu_usage_percent', cpu_percent, epoch)
                writer.add_scalar('system/memory_usage_percent', memory.percent, epoch)
                writer.add_scalar('system/memory_available_gb', memory.available / (1024**3), epoch)
                
                # GPU usage if available
                gpus = GPUtil.getGPUs()
                if gpus:
                    for i, gpu in enumerate(gpus):
                        writer.add_scalar(f'system/gpu_{i}_usage_percent', gpu.load * 100, epoch)
                        writer.add_scalar(f'system/gpu_{i}_memory_usage_percent', gpu.memoryUtil * 100, epoch)
                        writer.add_scalar(f'system/gpu_{i}_temperature', gpu.temperature, epoch)
            except Exception as e:
                # Silently continue if system monitoring fails
                pass
        
        # Log model parameter histograms and statistics every 10 epochs
        if epoch % 10 == 0:
            for name, param in model.named_parameters():
                if param.requires_grad:
                    writer.add_histogram(f'parameters/{name}', param.data, epoch)
                    # Add parameter statistics
                    writer.add_scalar(f'param_stats/{name}_mean', param.data.mean().item(), epoch)
                    writer.add_scalar(f'param_stats/{name}_std', param.data.std().item(), epoch)
                    writer.add_scalar(f'param_stats/{name}_min', param.data.min().item(), epoch)
                    writer.add_scalar(f'param_stats/{name}_max', param.data.max().item(), epoch)
                    
                    # Track weight magnitude distribution
                    if 'weight' in name:
                        weight_magnitude = torch.norm(param.data).item()
                        writer.add_scalar(f'weight_magnitudes/{name}', weight_magnitude, epoch)
        
        # Early stopping and best model selection based on minimum val_loss
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_epoch = epoch + 1
            best_val_metrics = val_metrics.copy()
            torch.save(model, output_path / 'best_model_full.pth')
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if epochs_since_improvement >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs. Best val_loss: {best_val_loss:.4f}")
            break

    writer.close()

    with open(output_path / 'training_history.json', 'w') as f:
        json.dump(history, f)

    # Save best epoch and validation metrics summary
    summary = {
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'best_val_metrics': best_val_metrics,
        'total_epochs': epoch + 1,
    }
    with open(output_path / 'training_summary.json', 'w') as f:
        json.dump(summary, f)
        
    model = torch.load(output_path / 'best_model_full.pth', map_location=device)

    return history, model





def collate_windows(batch):
    xs = torch.stack([torch.as_tensor(w.x, dtype=torch.float32) for w in batch], dim=0)
    ys = torch.tensor([int(w.y) for w in batch], dtype=torch.long)
    ps = torch.tensor([int(w.p) for w in batch], dtype=torch.long)
    metas = [w.meta for w in batch]
    return xs, ys, ps, metas


def param_count_by_module(model):
    """Return a dict with parameter counts grouped by the top-level module name and the total.

    Example: a parameter named 'encoder.conv1.weight' is grouped under 'encoder'.
    """
    counts = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        top = name.split('.')[0] if '.' in name else name
        counts[top] = counts.get(top, 0) + int(param.numel())
    total = sum(counts.values())
    return counts, int(total)
import numpy as np


def train_one_epoch_classifier(model, loader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0.0
    all_preds = []
    all_targets = []

    for xs, ys, ps, _ in loader:
        xs = xs.to(device)
        ys = ys.to(device)

        # xs shape from collate: (batch, 6, 128) - features x time
        # Need to match pre-training format: (batch, 1, 6, 128)
        xs = xs.unsqueeze(1)  # (batch, 1, 6, 128) - matches pre-training input shape
        xs = xs.permute(0, 1, 3, 2)

        optimizer.zero_grad()
        logits = model(xs)
        # print(logits.shape)
        # print(ys.shape)
        loss = criterion(logits, ys)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * xs.size(0)
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_preds.append(preds.detach().cpu())
        all_targets.append(ys.detach().cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    avg_loss = epoch_loss / len(loader.dataset)
    acc = accuracy_score(all_targets.numpy(), all_preds.numpy())
    f1_macro = f1_score(all_targets.numpy(), all_preds.numpy(), average='macro', labels=np.arange(12), zero_division=0)
    f1_weighted = f1_score(all_targets.numpy(), all_preds.numpy(), average='weighted', labels=np.arange(12),zero_division=0)

    return {
        'loss': avg_loss,
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
    }


def evaluate_classifier(model, loader, criterion, device):
    model.eval()
    epoch_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for xs, ys, ps, _ in loader:
            xs = xs.to(device)
            ys = ys.to(device)
            # xs shape from collate: (batch, 6, 128) - features x time
            # Need to match pre-training format: (batch, 1, 6, 128)
            xs = xs.unsqueeze(1)  # (batch, 1, 6, 128) - matches pre-training input shape
            xs = xs.permute(0, 1, 3, 2)


            logits = model(xs)
            loss = criterion(logits, ys)

            epoch_loss += loss.item() * xs.size(0)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(ys.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    avg_loss = epoch_loss / len(loader.dataset)
    acc = accuracy_score(all_targets.numpy(), all_preds.numpy())
    f1_macro = f1_score(all_targets.numpy(),    all_preds.numpy(), average='macro', labels=torch.unique(all_targets).numpy(), zero_division=0.0)
    f1_weighted = f1_score(all_targets.numpy(), all_preds.numpy(), average='weighted', labels=torch.unique(all_targets).numpy(), zero_division=0.0)

    return {
        'loss': avg_loss,
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
    }


def training_loop_classification(model, train_loader_classification, val_loader_classification, criterion_classification, optimizer_classification, device, epochs, results_path, args):
    best_val_loss = 0.0
    best_epoch = -1
    best_val_metrics = None
    history = {
        'epoch': [],
        'train_loss': [],
        'train_accuracy': [],
        'train_f1_macro': [],
        'train_f1_weighted': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_f1_macro': [],
        'val_f1_weighted': [],
    }
    patience = args.early_stopping
    epochs_since_improvement = 0

    writer = SummaryWriter(log_dir=str(results_path / 'tensorboard'))
    model.to(args.device)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_classification, mode='min', factor=0.5, patience=5
    )

    for epoch in range(args.epochs):
               
        train_metrics = train_one_epoch_classifier(model, train_loader_classification, optimizer_classification, criterion_classification, device)
        val_metrics = evaluate_classifier(model, val_loader_classification, criterion_classification, device)

        scheduler.step(val_metrics['loss'])

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_metrics['loss'])
        history['train_accuracy'].append(train_metrics['accuracy'])
        history['train_f1_macro'].append(train_metrics['f1_macro'])
        history['train_f1_weighted'].append(train_metrics['f1_weighted'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['val_f1_macro'].append(val_metrics['f1_macro'])
        history['val_f1_weighted'].append(val_metrics['f1_weighted'])

        print(
            f"Epoch {epoch+1}/{epochs} - "
            f"Train Loss: {train_metrics['loss']:.4f}, "
            f"Train Acc: {train_metrics['f1_macro']:.4f}, "
            f"Val Loss: {val_metrics['loss']:.4f}, "
            f"Val Acc: {val_metrics['f1_macro']:.4f}"
        )

        for k, v in train_metrics.items():
            writer.add_scalar(f'train/{k}', v, epoch)
        for k, v in val_metrics.items():
            writer.add_scalar(f'val/{k}', v, epoch)

        # Warm-up like your VQ-VAE: early stopping after 25 epochs
        
        if val_metrics['f1_macro'] > best_val_loss:
            best_val_loss = val_metrics['f1_macro']
            best_epoch = epoch + 1
            best_val_metrics = val_metrics.copy()
            # >>> explicitly state that this is the classifier <<<
            torch.save(model.state_dict(), results_path / f'best_model_classifier_{args.classifier_type}_backbonefreeze_{args.freeze_backbone}.pth')
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if epochs_since_improvement >= patience:
            print(
                f"Early stopping triggered at epoch {epoch+1}. "
                f"Best classifier val_loss: {best_val_loss:.4f}"
            )
            break

    writer.close()

    # Save classifier history and summary with explicit naming
    with open(results_path / f'training_history_classifier_{args.classifier_type}_backbonefreeze_{args.freeze_backbone}.json', 'w') as f:
        json.dump(history, f)

    summary = {
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'best_val_metrics': best_val_metrics,
        'total_epochs': epoch + 1,
    }
    with open(results_path / f'training_summary_classifier_{args.classifier_type}_backbonefreeze_{args.freeze_backbone}.json', 'w') as f:
        json.dump(summary, f)

    best_model = model
    best_path = results_path / f'best_model_classifier_{args.classifier_type}_backbonefreeze_{args.freeze_backbone}.pth'
    if best_path.exists():
        best_model.load_state_dict(torch.load(best_path, map_location=device))

    return history, best_model

def get_num_classes(dataset_name: str) -> int:
    if dataset_name == 'PAMAP2':
        return 12
    elif dataset_name == 'MHEALTH':
        return 12
    elif dataset_name == 'REALDISP':
        return 33
    elif dataset_name == 'WEAR':
        return 19
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
def cv_groups(dataset_name: str) -> int:
    if dataset_name == 'PAMAP2':
        return 2
    elif dataset_name == 'MHEALTH':
        return 2
    elif dataset_name == 'REALDISP':
        return 4
    elif dataset_name == 'WEAR':
        return 5
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
from pathlib import Path
import torch
import torch.nn as nn

def smart_load_checkpoint(path: Path, device="cpu"):
    """
    Returns (obj, kind)
    kind ∈ {"full_model", "state_dict", "checkpoint_dict"}
    """
    obj = torch.load(path, map_location=device)

    # Case 1: full pickled model
    if isinstance(obj, nn.Module):
        obj.to(device)
        obj.eval()
        return obj, "full_model"

    # Case 2: dict-like checkpoints
    if isinstance(obj, dict):
        # Common patterns
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return obj["state_dict"], "state_dict"
        if "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            return obj["model_state_dict"], "state_dict"

        # Could already be a raw state_dict: {param_name: tensor, ...}
        # Heuristic: values are tensors (or tensor-like)
        if len(obj) > 0 and all(torch.is_tensor(v) or (hasattr(v, "dtype") and hasattr(v, "shape")) for v in obj.values()):
            return obj, "state_dict"

        # Otherwise it's a richer checkpoint dict (optimizer, epoch, etc.)
        return obj, "checkpoint_dict"

    # Unknown
    return obj, "unknown"

import sys, types
import torch

def alias_old_paths():
    # Import the *current* module where the class now lives
    import Experiment10.models.VQVAE1 as new_mod  # <-- adjust if needed

    # Create Experiment5 as a package
    exp5 = types.ModuleType("Experiment5")
    exp5.__path__ = []  # mark as package

    # Create Experiment5.models as a package
    exp5_models = types.ModuleType("Experiment5.models")
    exp5_models.__path__ = []  # mark as package

    # Register in sys.modules
    sys.modules["Experiment5"] = exp5
    sys.modules["Experiment5.models"] = exp5_models
    sys.modules["Experiment5.models.VQVAE1"] = new_mod
    sys.modules["Experiment5.models.VQVAE"] = new_mod

    # Also attach attributes (helps some import flows)
    exp5.models = exp5_models
    exp5_models.VQVAE1 = new_mod



def main(args):

    set_seed(args.seed, args.deterministic)

    LOSO_splits = GetLOSOsplit(
        name_datastet=args.dataset_name,
        test_group_size=cv_groups(args.dataset_name),
        shuffle=False,
        seed=None,
        drop_last_incomplete=False,
    ).get_splits()

    train_participants, validation_participants, test_participants = LOSO_splits[args.cv_fold]

    print(f"Train Participants: {train_participants}")
    print(f"Validation Participants: {validation_participants}")
    print(f"Test Participants: {test_participants}")

    ds = get_dataset(args = args, train_subjects=train_participants, val_subjects=validation_participants, test_subjects=test_participants, use_cache=True, cache_dir='./cache')






    dataset_wrapper     = DatasetWrapper(dataset=ds)
    dataset_orientation = OrientationScenarios(wrapper=dataset_wrapper, sensor_name=args.body_position_1)

    train_ds             = dataset_orientation.original_dataset(split='train')
    train_ds_sampled     = sampling_function_per_class(dataset = train_ds, samples_per_class = args.samples_per_class, seed = args.seed)
    validation_ds        = dataset_orientation.original_dataset(split='val')
    test_ds_none         = test_ds_experiment(dataset_wrapper = dataset_wrapper, test_experiment="none", args=args)
    test_ds_random_walk  = test_ds_experiment(dataset_wrapper = dataset_wrapper, test_experiment="random_walk", args=args)
    test_ds_non_smooth_rotation  = test_ds_experiment(dataset_wrapper = dataset_wrapper, test_experiment="non_smooth_rotation", args=args)

    print(f"The original dataset {train_ds[0].x.shape}")
    #Classification Datasets
    train_loader_classification      = torch.utils.data.DataLoader(train_ds_sampled,            batch_size= 128, shuffle=True,  num_workers=args.num_workers, collate_fn = collate_windows)
    val_loader_classification        = torch.utils.data.DataLoader(validation_ds,               batch_size= 128, shuffle=False,  num_workers=args.num_workers, collate_fn = collate_windows)


    test_loader_none                 = torch.utils.data.DataLoader(test_ds_none,                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_windows)
    test_loader_random_walk          = torch.utils.data.DataLoader(test_ds_random_walk,         batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_windows)
    test_loader_non_smooth_rotation  = torch.utils.data.DataLoader(test_ds_non_smooth_rotation, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_windows)

    model_path = Path(args.output_path) / "results" / f"dataset_{args.dataset_name}" / f"position_{args.body_position}" /f"fold_{args.cv_fold}" / f"SiamSiamMAEGramm" / f"seed_{args.seed}" / f"prob_{args.probability}_maxangle_{args.max_angle_augmentation}_tao_{args.tao}_view_{args.rotation_view}"
    results_path = Path(args.output_path) / "results" / f"dataset_{args.dataset_name}" / f"position_{args.body_position}" /f"fold_{args.cv_fold}" / f"SiamSiamMAEGramm" / f"seed_{args.seed}" / f"prob_{args.probability}_maxangle_{args.max_angle_augmentation}_tao_{args.tao}_view_{args.rotation_view}" / "LowDataRegimes" / f"samples_per_class_{args.samples_per_class}" / f"from _{args.body_position}_to_{args.body_position_1}"
    results_path.mkdir(parents=True, exist_ok=True)
    num_classes = get_num_classes(args.dataset_name)

    dataset_config = {
        'train_length': len(train_ds_sampled),
        'validation_length': len(validation_ds),
        'test_length_none': len(test_ds_none),
        'test_length_random_walk': len(test_ds_random_walk),
        'test_length_non_smooth_rotation': len(test_ds_non_smooth_rotation),
        'train_batches': len(train_loader_classification),
        'batch_size': args.batch_size,
        'validation_batches': len(val_loader_classification),
        'test_batches_none': len(test_loader_none),
        'test_batches_random_walk': len(test_loader_random_walk),
        'test_batches_non_smooth_rotation': len(test_loader_non_smooth_rotation),
        'num_classes': num_classes,
        'input_channels': train_ds_sampled[0].x.shape[0],
        'sequence_length': train_ds_sampled[0].x.shape[1],
        'body_position_source': args.body_position,
        'body_position_target': args.body_position_1,
    }

    training_config = {
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'batch_size': args.batch_size,
        'model_type': "VQVAE_2codebooks",
        'device': args.device,
        'early_stopping': args.early_stopping,
        'num_workers': args.num_workers,
        'seed': args.seed,
        'deterministic': args.deterministic 

    }

    experiments_config = {
        'tao': args.tao,
        'probability': args.probability,
        'max_angle_deg': args.max_angle_deg
    }

    

    print(f"Number of training samples: {dataset_config['train_length']}")
    print(f"Number of validation samples: {dataset_config['validation_length']}")
    print(f"Number of test samples: {dataset_config['test_length_none']}")

    print(f"Number of training batches: {dataset_config['train_batches']}")
    print(f"Number of validation batches: {dataset_config['validation_batches']}")
    print(f"Number of test batches: {dataset_config['test_batches_none']}")
    print(f"Input channels: {dataset_config['input_channels']}")
    print(f"Number of classes: {dataset_config['num_classes']}")

    T, S = dataset_config['sequence_length'], dataset_config['input_channels']

    print(f"The sequence length is {T} and the input channels are {S}")

    h_dim = 64
    res_h_dim = 128
    n_res_layers = 2
    embedding_dim = 64

    enc_1 =   VQVAEEncoderForMaskCAE(
        in_dim=S,
        h_dim=h_dim,
        n_res_layers=n_res_layers,
        res_h_dim=res_h_dim,
        embedding_dim=embedding_dim
    )

    enc_2 =   VQVAEEncoderForMaskCAE(
        in_dim=S,
        h_dim=h_dim,
        n_res_layers=n_res_layers,
        res_h_dim=res_h_dim,
        embedding_dim=embedding_dim
    )

    dec = VQVAEDecoderForMaskCAE(
        embedding_dim=embedding_dim,
        h_dim=h_dim,
        n_res_layers=n_res_layers,
        res_h_dim=res_h_dim,
        out_dim=S
    )

    model = SiamMaskCAE_views_Gramm(
        encoder_1d_siamese_1=enc_1,
        decoder_1d=dec,
        input_size=(T, S),
        mask_ratio=0.3,
        sup_window_length=True,
        w_recon=1.0,
        w_siamese=0.5
    )

    training_config['parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with open(results_path / 'dataset_config.json', 'w') as f:
        json.dump(dataset_config, f)
    with open(results_path / 'training_config.json', 'w') as f:
        json.dump(training_config, f)
    with open(results_path / 'experiments_config.json', 'w') as f:
        json.dump(experiments_config, f)

    

    #Save parameter breakdown for the trained VQVAE model
    # try:
    #     vq_counts, vq_total = param_count_by_module(trained_model)
    #     param_report = {
    #         'vqvae': {'components': vq_counts, 'total': vq_total},
    #         'combined_total': int(vq_total)
    #     }
    #     with open(results_path / 'parameter_counts.json', 'w') as f:
    #         json.dump(param_report, f)
    #     print('Saved parameter counts to', results_path / 'parameter_counts.json')
    # except Exception as e:
    #     print('Warning: could not compute/save parameter counts:', e)
        
        
    classifier = ['Linear', 'MLP']
    frozen = [True, False]

    for backbone_frozen, classifier_type in itertools.product(frozen, classifier):
        args.freeze_backbone = backbone_frozen
        args.classifier_type = classifier_type
        alias_old_paths()

        
        ckpt_obj, kind = smart_load_checkpoint(model_path / "best_model_full.pth", device=args.device)

        if kind == "full_model":
            final_model = ckpt_obj

        elif kind == "state_dict":
            final_model = build_model(args)  # <-- your constructor / factory
            missing, unexpected = final_model.load_state_dict(ckpt_obj, strict=False)
            final_model.to(args.device).eval()
            print("Loaded state_dict.",
                f"missing={len(missing)} unexpected={len(unexpected)}")

        elif kind == "checkpoint_dict":
            # if it's a richer dict, you decide what to use
            state = ckpt_obj.get("state_dict") or ckpt_obj.get("model_state_dict")
            if state is None:
                raise RuntimeError(f"Checkpoint dict has no state_dict keys: {ckpt_obj.keys()}")
            final_model = build_model(args)
            final_model.load_state_dict(state, strict=False)
            final_model.to(args.device).eval()

        else:
            raise RuntimeError(f"Unrecognized checkpoint format: {type(ckpt_obj)}")
                    
            
            
        set_seed(args.seed, args.deterministic)
        #Classification Datasets
        train_loader_classification      = torch.utils.data.DataLoader(train_ds_sampled,            batch_size= 128, shuffle=True,  num_workers=args.num_workers, collate_fn = collate_windows)
        val_loader_classification        = torch.utils.data.DataLoader(validation_ds,               batch_size= 128, shuffle=False,  num_workers=args.num_workers, collate_fn = collate_windows)


        test_loader_none                 = torch.utils.data.DataLoader(test_ds_none,                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_windows)
        test_loader_random_walk          = torch.utils.data.DataLoader(test_ds_random_walk,         batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_windows)
        test_loader_non_smooth_rotation  = torch.utils.data.DataLoader(test_ds_non_smooth_rotation, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_windows)


        HARModel = HARMaskCAEClass(
            maskcae_model= final_model,
            num_classes=dataset_config["num_classes"],
            freeze_backbone=args.freeze_backbone,
            feature_dim= 64,
            classifier_type = args.classifier_type
        )


        criterion_classification = nn.CrossEntropyLoss()
        optimizer_classification = torch.optim.AdamW(HARModel.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)



        history_classification, best_model = training_loop_classification(HARModel, train_loader_classification, val_loader_classification, criterion_classification, optimizer_classification, args.device, args.epochs, results_path, args)

        device = args.device
        # Final test metrics (explicitly saved as classifier test metrics)
        # Ensure the model is moved to the correct device and the classifier loss is used
        best_model.to(device)
        test_metrics = {
            'none': evaluate_classifier(best_model, test_loader_none, criterion_classification, device),
            'random_walk': evaluate_classifier(best_model, test_loader_random_walk, criterion_classification, device),
            'non_smooth_rotation': evaluate_classifier(best_model, test_loader_non_smooth_rotation, criterion_classification, device),
        }
        print(f"Classifier test metrics (Classifier = {args.classifier_type} | Frozen Encoder = {args.freeze_backbone}) :", test_metrics)

        with open(results_path / f'test_metrics_classifier_{args.classifier_type}_backbonefreeze_{args.freeze_backbone}.json', 'w') as f:
            json.dump(test_metrics, f)

    # Save parameter breakdowns for the trained SimCLR encoder and final HAR classifier
    try:
        simclr_counts, simclr_total = param_count_by_module(trained_model)
        har_counts, har_total       = param_count_by_module(best_model)

        param_report = {
            'simclr': {'components': simclr_counts, 'total': simclr_total},
            'har_classifier': {'components': har_counts, 'total': har_total},
            'combined_total': int(simclr_total + har_total)
        }

        with open(results_path / 'parameter_counts.json', 'w') as f:
            json.dump(param_report, f)

        print('Saved parameter counts to', results_path / 'parameter_counts.json')
    except Exception as e:
        print('Warning: could not compute/save parameter counts:', e)

if __name__ == "__main__":
    args = parse_arguments()
    main(args)