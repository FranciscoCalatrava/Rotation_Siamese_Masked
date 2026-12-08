import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from Experiment10.utils.OrientationScenarios import QuaternionHelpers

def train_one_epoch(model, train_loader, optimizer, criterion, device):
	model.train()
	running_loss = 0.0
	all_preds = []
	all_targets = []
	for inputs, targets, *rest in train_loader:
		inputs, targets = inputs.to(device), targets.to(device)
		optimizer.zero_grad()
		outputs = model(inputs)
		loss = criterion(outputs, targets)
		loss.backward()
		optimizer.step()
		running_loss += loss.item() * inputs.size(0)
		probs = F.softmax(outputs, dim=1)
		preds = torch.argmax(probs, dim=1)
		all_preds.extend(preds.cpu().numpy())
		all_targets.extend(targets.cpu().numpy())
	epoch_train_loss = running_loss / len(train_loader.dataset)
	labels = sorted(set(all_targets))
	accuracy = accuracy_score(all_targets, all_preds)
	f1_macro = f1_score(all_targets, all_preds, average='macro', labels=labels)
	f1_weighted = f1_score(all_targets, all_preds, average='weighted', labels=labels)
	metrics = {
		'train_loss': epoch_train_loss,
		'train_accuracy': accuracy,
		'train_f1_macro': f1_macro,
		'train_f1_weighted': f1_weighted
	}
	return metrics

def evaluate_model(model, val_loader, criterion, device, type='val'):
	model.eval()
	val_loss = 0.0
	all_preds = []
	all_targets = []
	with torch.no_grad():
		for inputs, targets, *rest in val_loader:
			inputs, targets = inputs.to(device), targets.to(device)
			outputs = model(inputs)
			loss = criterion(outputs, targets)
			val_loss += loss.item() * inputs.size(0)
			probs = F.softmax(outputs, dim=1)
			preds = torch.argmax(probs, dim=1)
			all_preds.extend(preds.cpu().numpy())
			all_targets.extend(targets.cpu().numpy())
	epoch_val_loss = val_loss / len(val_loader.dataset)
	labels = sorted(set(all_targets))
	accuracy = accuracy_score(all_targets, all_preds)
	f1_macro = f1_score(all_targets, all_preds, average='macro', labels=labels)
	f1_weighted = f1_score(all_targets, all_preds, average='weighted', labels=labels)
	metrics = {
		f'{type}_loss': epoch_val_loss,
		f'{type}_accuracy': accuracy,
		f'{type}_f1_macro': f1_macro,
		f'{type}_f1_weighted': f1_weighted
	}
	return metrics


def quaternion_loss(q_pred, q_gt):
    """
    q_pred, q_gt: (B, 4)
    Invariant to q and -q representing the same rotation.
    """
    # normalize
    q_pred = q_pred / (q_pred.norm(dim=-1, keepdim=True) + 1e-8)
    q_gt   = q_gt   / (q_gt.norm(dim=-1, keepdim=True) + 1e-8)

    diff1 = (q_pred - q_gt).pow(2).sum(dim=-1)   # (B,)
    diff2 = (q_pred + q_gt).pow(2).sum(dim=-1)   # (B,)
    loss = torch.min(diff1, diff2).mean()
    return loss


def apply_quaternion_to_signal(rotated: torch.Tensor, quaterninon: torch.Tensor) -> torch.Tensor:
    quaternion_helper = QuaternionHelpers()
    rotated_clone = rotated.clone()
    rotated_clone = rotated_clone.permute(0,2,1)
    q_rot_to_ori = quaternion_helper.quaternion_conjugate(quaterninon)
    rotation_matrix = quaternion_helper.quaternion_to_rotation_matrix(q_rot_to_ori)
    corrected = quaternion_helper.apply_rotation_to_signal_1(signal=rotated_clone, rotation_matrix=rotation_matrix)
    return corrected

      


def train_one_epoch_vqvae(model, train_loader, optimizer, criterion, device, args):
    model.train()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    for batch in train_loader:
        x_orig, rotated, label, _, quaternion = batch
        x_orig     = x_orig.to(device)      # (B, 6, T)
        rotated    = rotated.to(device)     # (B, 6, T)
        label      = label.to(device)
        quaternion = quaternion.to(device)  # (B, 4) - ground truth rotation
        
        optimizer.zero_grad()
        
        # Forward pass
        embedding_loss, x_hat, perplexity, quat_pred, motion_codes, rotation_codes = model(rotated)
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        
        # 1. Reconstruction loss: decoded output vs original
        recon_loss = criterion(x_hat, x_orig)
        
        # 2. Quaternion prediction loss
        quat_reg_loss = quaternion_loss(quat_pred, quaternion)
        
        # 3. Consistency losses
        # Apply predicted quaternion to rotated signal to get corrected signal
        corrected = apply_quaternion_to_signal(rotated, quat_pred)  # "undo" rotation
        
        # 3a. Corrected should match original
        consistency_orig_loss = criterion(corrected, x_orig)
        
        # 3b. Corrected should match reconstructed (both paths to canonical frame)
        consistency_recon_loss = criterion(corrected, x_hat)
        
        # Total loss
        loss = (recon_loss + 
                embedding_loss + 
                lambda_quat * quat_reg_loss +
                lambda_consistency_orig * consistency_orig_loss +
                lambda_consistency_recon * consistency_recon_loss)
        
        loss.backward()
        optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_emb_loss += embedding_loss.item()
        total_quat_loss += quat_reg_loss.item()
        total_consistency_orig_loss += consistency_orig_loss.item()
        total_consistency_recon_loss += consistency_recon_loss.item()
        total_perplexity += perplexity.item()
        num_batches += 1
    
    metrics = {
        "loss": total_loss / num_batches,
        "recon_loss": total_recon_loss / num_batches,
        "embedding_loss": total_emb_loss / num_batches,
        "quat_loss": total_quat_loss / num_batches,
        "consistency_orig_loss": total_consistency_orig_loss / num_batches,
        "consistency_recon_loss": total_consistency_recon_loss / num_batches,
        "perplexity": total_perplexity / num_batches,
        "num_batches": num_batches,
    }
    
    return metrics
import random
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO
from PIL import Image
@torch.no_grad()
def evaluate_vqvae(model, val_loader, criterion, device, args, writer, epoch):
    model.eval()
    model = model.to(args.device)
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    

    for batch_idx, batch in enumerate(val_loader):
        x_orig, rotated, label, _, quaternion = batch
        x_orig     = x_orig.to(device)      # (B, 6, T)
        rotated    = rotated.to(device)     # (B, 6, T)
        label      = label.to(device)
        quaternion = quaternion.to(device)  # (B, 4) - ground truth rotation
        # Forward pass
        embedding_loss, x_hat, perplexity, quat_pred, motion_codes, rotation_codes = model(rotated)
        # 1. Reconstruction loss: decoded output vs original
        recon_loss = criterion(x_hat, x_orig)
        # 2. Quaternion prediction loss
        quat_reg_loss = quaternion_loss(quat_pred, quaternion)
        # 3. Consistency losses
        # Apply predicted quaternion to rotated signal to get corrected signal
        corrected = apply_quaternion_to_signal(rotated, quat_pred)  # "undo" rotation
        # 3a. Corrected should match original
        consistency_orig_loss = criterion(corrected, x_orig)
        # 3b. Corrected should match reconstructed (both paths to canonical frame)
        consistency_recon_loss = criterion(corrected, x_hat)
        # Total loss
        loss = (recon_loss + 
                embedding_loss + 
                lambda_quat * quat_reg_loss +
                lambda_consistency_orig * consistency_orig_loss +
                lambda_consistency_recon * consistency_recon_loss)
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_emb_loss += embedding_loss.item()
        total_quat_loss += quat_reg_loss.item()
        total_consistency_orig_loss += consistency_orig_loss.item()
        total_consistency_recon_loss += consistency_recon_loss.item()
        total_perplexity += perplexity.item()
        num_batches += 1
        # Log grid of signals to TensorBoard (once per validation)
    if (writer is not None):
        n_samples = min(10, x_orig.shape[0])
        idxs = np.random.choice(x_orig.shape[0], n_samples, replace=False)
        fig, axes = plt.subplots(n_samples, 1, figsize=(8, 2*n_samples))
        if n_samples == 1:
            axes = [axes]
        for row, i in enumerate(idxs):
            orig = x_orig[i].detach().cpu().numpy()[:, 0]  # x-axis
            rot = rotated[i].detach().cpu().numpy()[0, :]  # x-axis
            corr = corrected[i].detach().cpu().numpy()[:, 0]  # x-axis
            
            # print(orig.shape)
            # print(rot.shape)
            # print(corr.shape)
            ax = axes[row]
            ax.plot(orig, label='Original', color='b')
            ax.plot(rot, label='Rotated', color='r')
            ax.plot(corr, label='Corrected', color='g')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_ylabel(f'Sample {i}')
            if row == 0:
                ax.legend(loc='upper right')
        plt.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf).convert('RGB')  # force 3 channels
        img_np = np.array(img)                # (H, W, 3)
        plt.close(fig)
        img_np = np.transpose(img_np, (2, 0, 1))  # (3, H, W)
        writer.add_image('val_signals_grid', img_np, epoch, dataformats='CHW')
    
    metrics = {
        "loss": total_loss / num_batches,
        "recon_loss": total_recon_loss / num_batches,
        "embedding_loss": total_emb_loss / num_batches,
        "quat_loss": total_quat_loss / num_batches,
        "consistency_orig_loss": total_consistency_orig_loss / num_batches,
        "consistency_recon_loss": total_consistency_recon_loss / num_batches,
        "perplexity": total_perplexity / num_batches,
        "num_batches": num_batches,
    }
    
    return metrics

def train_one_epoch_Siamese(model, train_loader, optimizer, device):
    model.train()
    
    # Loss weights

    total_loss = 0.0
    total_recon_loss = 0.0
    num_batches = 0
    criterion = nn.CosineSimilarity(dim=1).to(device)
    
    for batch in train_loader:
        views1,views2, *rest  = batch
        views1               = views1.to(device)      # (B, 6, T)
        views2               = views2.to(device)      # (B, 6, T)


        
        optimizer.zero_grad()
        
        # Forward pass
        p1, p2, z1, z2 = model(views1, views2)

        loss_siam = -(criterion(p1, z2).mean() + criterion(p2, z1).mean()) * 0.5
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        

        # Total loss
        loss = (loss_siam)
        
        loss.backward()
        optimizer.step()
        
        # Accumulate metrics
        total_loss += loss_siam.item()
        total_recon_loss += loss_siam.item()
        num_batches += 1
    
    metrics = {
        "loss": total_loss / num_batches,
        "num_batches": num_batches,
    }
    
    return metrics


def eval_one_epoch_Siamese(model, val_loader, device):
    model.eval()
    
    # Loss weights

    total_loss = 0.0
    total_recon_loss = 0.0
    num_batches = 0
    criterion = nn.CosineSimilarity(dim=1).to(device)
    
    for batch in val_loader:
        views1,views2, *rest  = batch
        views1               = views1.to(device)      # (B, 6, T)
        views2               = views2.to(device)      # (B, 6, T)

        
        # Forward pass
        p1, p2, z1, z2 = model(views1, views2)

        loss_siam = -(criterion(p1, z2).mean() + criterion(p2, z1).mean()) * 0.5
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        

        # Total loss
        loss = (loss_siam)
        
        
        # Accumulate metrics
        total_loss += loss_siam.item()
        total_recon_loss += loss_siam.item()
        num_batches += 1
    
    metrics = {
        "loss": total_loss / num_batches,
        "num_batches": num_batches,
    }
    
    return metrics





def train_one_epoch_BYOL(model, train_loader, optimizer, device):
    model.train()
    
    # Loss weights

    total_loss = 0.0
    total_recon_loss = 0.0
    num_batches = 0
    
    for batch in train_loader:
        views, *rest  = batch
        views = [v.to(device, non_blocking=True) for v in views]


        
        optimizer.zero_grad()
        
        # Forward pass
        byol_loss = model(views)
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        

        # Total loss
        loss = (byol_loss)
        
        loss.backward()
        optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += byol_loss.item()
        num_batches += 1
    
    metrics = {
        "loss": total_loss / num_batches,
        "num_batches": num_batches,
    }
    
    return metrics


def eval_one_epoch_BYOL(model, val_loader, device):
    model.eval()
    
    # Loss weights

    total_loss = 0.0
    total_recon_loss = 0.0
    num_batches = 0
    
    for batch in val_loader:
        views, *rest  = batch
        views = [v.to(device, non_blocking=True) for v in views]


        
        # Forward pass
        byol_loss = model(views)
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        

        # Total loss
        loss = (byol_loss)
        
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += byol_loss.item()
        num_batches += 1
    
    metrics = {
        "loss": total_loss / num_batches,
        "num_batches": num_batches,
    }
    
    return metrics

def content_cosine_loss(z1, z2, eps=1e-8):
    c1 = F.normalize(z1.mean(dim=-1), dim=-1, eps=eps)
    c2 = F.normalize(z2.mean(dim=-1), dim=-1, eps=eps)
    return 1.0 - (c1 * c2).sum(dim=-1).mean()



def train_one_epoch_MAEOurs_Reconstruction(model, train_loader, optimizer, criterion, device, args, writer=None, global_step=0):
    model.train()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_temp_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    # For gradient monitoring
    gradient_norms = {}
    
    for batch_idx, batch in enumerate(train_loader):
        x_orig, x_rotated, *rest = batch
        x_orig     = x_orig.to(device)      # (B, 6, T)
        x_rotated  = x_rotated.to(device)     # (B, 6, T)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs_1 = model(x_rotated.permute(0,2,1).unsqueeze(1), x_rotated.permute(0,2,1).unsqueeze(1), quat_target = None)
        
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        

        # Total loss and individual components
        loss = (outputs_1['loss'])
        current_recon_loss = outputs_1.get('recon_loss', 0.0)
        current_quat_loss  = outputs_1.get('quat_loss', 0.0)
        current_dis_loss   = outputs_1.get('dis_loss', 0.0)
        current_temp_loss  = outputs_1.get('temp_loss', 0.0)
        
        loss.backward()
        
        # Compute gradient norms for TensorBoard
        total_grad_norm = 0.0
        if writer is not None:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.data.norm(2).item()
                    total_grad_norm += grad_norm ** 2
                    module_name = name.split('.')[0] if '.' in name else name
                    if module_name not in gradient_norms:
                        gradient_norms[module_name] = []
                    gradient_norms[module_name].append(grad_norm)
            
            total_grad_norm = total_grad_norm ** 0.5
            
            # Log total gradient norm every batch
            if batch_idx % 10 == 0:
                current_step = global_step + batch_idx
                writer.add_scalar('gradients/total_norm', total_grad_norm, current_step)
                
                # Detect gradient explosion (simple threshold)
                if total_grad_norm > 10.0:
                    writer.add_scalar('gradients/explosion_detected', 1.0, current_step)
                else:
                    writer.add_scalar('gradients/explosion_detected', 0.0, current_step)
        
        optimizer.step()
        
        # Log per-batch metrics to TensorBoard
        if writer is not None and batch_idx % 10 == 0:  # Log every 10 batches
            current_step = global_step + batch_idx
            writer.add_scalar('batch/loss', loss.item(), current_step)
            writer.add_scalar('batch/recon_loss', current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss, current_step)
            if current_quat_loss is not None and current_quat_loss != 0:
                writer.add_scalar('batch/quat_loss', current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss, current_step)
            if current_dis_loss is not None and current_dis_loss != 0:
                writer.add_scalar('batch/dis_loss', current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss, current_step)
            
            # Log learning rate
            current_lr = optimizer.param_groups[0]['lr']
            writer.add_scalar('batch/learning_rate', current_lr, current_step)
        
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += (current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss)
        if current_quat_loss is not None and current_quat_loss != 0:
            total_quat_loss += (current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss)
        if current_dis_loss is not None and current_dis_loss != 0:
            total_emb_loss += (current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss)
        if current_temp_loss is not None and current_temp_loss != 0:
            total_temp_loss += (current_temp_loss.item() if isinstance(current_temp_loss, torch.Tensor) else current_temp_loss)
        num_batches += 1
    
    # Log average gradient norms to TensorBoard
    if writer is not None:
        for module_name, grad_list in gradient_norms.items():
            avg_grad_norm = sum(grad_list) / len(grad_list)
            writer.add_scalar(f'gradients/{module_name}', avg_grad_norm, global_step)
    
    metrics = {
        "loss": total_loss / num_batches,
        "recon_loss": total_recon_loss / num_batches,
        "quat_loss": total_quat_loss / num_batches,
        "dis_loss": total_emb_loss / num_batches,
        "temp_loss": total_temp_loss / num_batches,
        "num_batches": num_batches,
    }
    
    # Add optional loss components only if they were computed
    if total_quat_loss > 0:
        metrics["quat_loss"] = total_quat_loss / num_batches
    if total_emb_loss > 0:
        metrics["dis_loss"] = total_emb_loss / num_batches
    if total_temp_loss > 0:
        metrics["temp_loss"] = total_temp_loss / num_batches
    return metrics


def eval_one_epoch_MAEOurs_Reconstruction(model, val_loader, device, args, writer=None, global_step=0):
    model.eval()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_temp_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in val_loader:
            x_orig, x_rotated, *rest = batch
            x_orig     = x_orig.to(device)      # (B, 6, T)
            x_rotated  = x_rotated.to(device)     # (B, 6, T)
            
        
            
            # Forward pass
            outputs_1 = model(x_rotated.permute(0,2,1).unsqueeze(1), x_rotated.permute(0,2,1).unsqueeze(1), quat_target=None)
        
        
    

            # print(x_hat.shape)
            # print(x_orig.shape)
            

            # Total loss and individual components
            loss = (outputs_1['loss'])
            current_recon_loss = outputs_1.get('recon_loss', 0.0)
            current_quat_loss = outputs_1.get('quat_loss', 0.0)
            current_dis_loss = outputs_1.get('dis_loss', 0.0)
            current_temp_loss = outputs_1.get('temp_loss', 0.0)

            # Accumulate metrics
            total_loss += loss.item()
            total_recon_loss += (current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss)
            if current_quat_loss is not None and current_quat_loss != 0:
                total_quat_loss += (current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss)
            if current_dis_loss is not None and current_dis_loss != 0:
                total_emb_loss += (current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss)
            if current_temp_loss is not None and current_temp_loss != 0:
                total_temp_loss += (current_temp_loss.item() if isinstance(current_temp_loss, torch.Tensor) else current_temp_loss)
            num_batches += 1
    
    metrics = {
        "loss": total_loss / num_batches,
        "recon_loss": total_recon_loss / num_batches,
        "quat_loss": total_quat_loss / num_batches,
        "dis_loss": total_emb_loss / num_batches,
        "temp_loss": total_temp_loss / num_batches,
        "num_batches": num_batches,
    }
    
    # Add optional loss components only if they were computed
    if total_quat_loss > 0:
        metrics["quat_loss"] = total_quat_loss / num_batches
    if total_emb_loss > 0:
        metrics["dis_loss"] = total_emb_loss / num_batches
    if total_temp_loss > 0:
        metrics["temp_loss"] = total_temp_loss / num_batches
    
    return metrics



def train_one_epoch_MAEOurs(model, train_loader, optimizer, criterion, device, args, writer=None, global_step=0):
    model.train()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_temp_loss = 0.0
    total_siamese_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    # For gradient monitoring
    gradient_norms = {}
    
    for batch_idx, batch in enumerate(train_loader):
        x_orig, x_rotated, quaternion, label, pid = batch
        x_orig     = x_orig.to(device)      # (B, 6, T)
        x_rotated  = x_rotated.to(device)     # (B, 6, T)
        quaternion = quaternion.to(device)  # (B, 4) - ground truth rotation

        
        
        optimizer.zero_grad()



        
        # Forward pass
        x_rotated_transformed = x_rotated.permute(0,2,1).unsqueeze(1)  # (B, 1, T, S)
        x_orig_transformed = x_orig.permute(0,2,1).unsqueeze(1)        # (B, 1, T, S)
        
        outputs_1 = model(x_rotated_transformed, x_orig_transformed,x_orig_transformed,  quat_target=quaternion.squeeze(-1))

        
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        

        # Total loss and individual components
        loss = outputs_1['loss'] # + content_cosine_loss(z_recon_1, z_recon_2)
        current_recon_loss = outputs_1.get('recon_loss', 0.0)
        current_quat_loss  = outputs_1.get('quat_loss', 0.0)
        current_dis_loss   = outputs_1.get('dis_loss', 0.0)
        current_siamese_loss = outputs_1.get('siamese_loss', 0.0)
        current_temp_loss  = outputs_1.get('temp_loss', 0.0)
        quat_pred = outputs_1.get('quat_pred', None)
        
        # Log quaternion predictions distribution to TensorBoard
        if writer is not None and quat_pred is not None and batch_idx % 10 == 0:
            current_step = global_step + batch_idx
            # Log histogram for each quaternion component
            writer.add_histogram('/train/quat_pred/w', quat_pred[:, 0], current_step)
            writer.add_histogram('/train/quat_pred/x', quat_pred[:, 1], current_step)
            writer.add_histogram('/train/quat_pred/y', quat_pred[:, 2], current_step)
            writer.add_histogram('/train/quat_pred/z', quat_pred[:, 3], current_step)
            # Log full quaternion norm (should be ~1.0 since they're normalized)
            quat_norms = torch.norm(quat_pred, dim=-1)
            writer.add_histogram('/train/quat_pred/norm', quat_norms, current_step)
            writer.add_scalar('/train/quat_pred/mean_norm', quat_norms.mean().item(), current_step)
        
        loss.backward()
        
        # Compute gradient norms for TensorBoard
        total_grad_norm = 0.0
        if writer is not None:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.data.norm(2).item()
                    total_grad_norm += grad_norm ** 2
                    module_name = name.split('.')[0] if '.' in name else name
                    if module_name not in gradient_norms:
                        gradient_norms[module_name] = []
                    gradient_norms[module_name].append(grad_norm)
            
            total_grad_norm = total_grad_norm ** 0.5
            
            # Log total gradient norm every batch
            if batch_idx % 10 == 0:
                current_step = global_step + batch_idx
                writer.add_scalar('gradients/total_norm', total_grad_norm, current_step)
                
                # Detect gradient explosion (simple threshold)
                if total_grad_norm > 10.0:
                    writer.add_scalar('gradients/explosion_detected', 1.0, current_step)
                else:
                    writer.add_scalar('gradients/explosion_detected', 0.0, current_step)
        
        optimizer.step()
        
        # Log per-batch metrics to TensorBoard
        if writer is not None and batch_idx % 10 == 0:  # Log every 10 batches
            current_step = global_step + batch_idx
            writer.add_scalar('batch/loss', loss.item(), current_step)
            writer.add_scalar('batch/recon_loss', current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss, current_step)
            if current_quat_loss is not None and current_quat_loss != 0:
                writer.add_scalar('batch/quat_loss', current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss, current_step)
            if current_dis_loss is not None and current_dis_loss != 0:
                writer.add_scalar('batch/dis_loss', current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss, current_step)
            if current_siamese_loss is not None and current_siamese_loss != 0:
                writer.add_scalar('batch/siamese_loss', current_siamese_loss.item() if isinstance(current_siamese_loss, torch.Tensor) else current_siamese_loss, current_step)
            
            # Log learning rate
            current_lr = optimizer.param_groups[0]['lr']
            writer.add_scalar('batch/learning_rate', current_lr, current_step)
        
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += (current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss)
        if current_quat_loss is not None and current_quat_loss != 0:
            total_quat_loss += (current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss)
        if current_dis_loss is not None and current_dis_loss != 0:
            total_emb_loss += (current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss)
        if current_temp_loss is not None and current_temp_loss != 0:
            total_temp_loss += (current_temp_loss.item() if isinstance(current_temp_loss, torch.Tensor) else current_temp_loss)
        if current_siamese_loss is not None and current_siamese_loss != 0:
            total_siamese_loss += (current_siamese_loss.item() if isinstance(current_siamese_loss, torch.Tensor) else current_siamese_loss)
        num_batches += 1
    
    # Log average gradient norms to TensorBoard
    if writer is not None:
        for module_name, grad_list in gradient_norms.items():
            avg_grad_norm = sum(grad_list) / len(grad_list)
            writer.add_scalar(f'gradients/{module_name}', avg_grad_norm, global_step)
    
    metrics = {
        "loss": total_loss / num_batches,
        "recon_loss": total_recon_loss / num_batches,
        "siamese_loss": total_siamese_loss / num_batches,
        "num_batches": num_batches,
    }
    
    # Add optional loss components only if they were computed
    if total_quat_loss > 0:
        metrics["quat_loss"] = total_quat_loss / num_batches
    if total_emb_loss > 0:
        metrics["dis_loss"] = total_emb_loss / num_batches
    if total_temp_loss > 0:
        metrics["temp_loss"] = total_temp_loss / num_batches
    return metrics


def eval_one_epoch_MAEOurs(model, val_loader, device, args, writer=None, global_step=0):
    model.eval()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_temp_loss = 0.0
    total_siamese_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    # Store last quat_pred for logging
    last_quat_pred = None
    
    with torch.no_grad():
        for batch in val_loader:
            x_orig, x_rotated, quaternion, label, pid = batch
            x_orig     = x_orig.to(device)      # (B, 6, T)
            x_rotated  = x_rotated.to(device)     # (B, 6, T)
            quaternion = quaternion.to(device)  # (B, 4) - ground truth rotation
        
        
            
            x_rotated_transformed = x_rotated.permute(0,2,1).unsqueeze(1)  # (B, 1, T, S)
            x_orig_transformed = x_orig.permute(0,2,1).unsqueeze(1)        # (B, 1, T, S)
            
            outputs_1 = model(x_rotated_transformed, x_orig_transformed,x_orig_transformed,  quat_target=quaternion.squeeze(-1))

    

            # print(x_hat.shape)
            # print(x_orig.shape)
            

            # Total loss and individual components
            loss = (outputs_1['loss'])
            current_recon_loss = outputs_1.get('recon_loss', 0.0)
            current_quat_loss = outputs_1.get('quat_loss', 0.0)
            current_dis_loss = outputs_1.get('dis_loss', 0.0)
            current_temp_loss = outputs_1.get('temp_loss', 0.0)
            current_siamese_loss = outputs_1.get('siamese_loss', 0.0)
            quat_pred = outputs_1.get('quat_pred', None)
            
            # Keep the last quat_pred for logging
            if quat_pred is not None:
                last_quat_pred = quat_pred

            # Accumulate metrics
            total_loss += loss.item()
            total_recon_loss += (current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss)
            if current_quat_loss is not None and current_quat_loss != 0:
                total_quat_loss += (current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss)
            if current_dis_loss is not None and current_dis_loss != 0:
                total_emb_loss += (current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss)
            if current_temp_loss is not None and current_temp_loss != 0:
                total_temp_loss += (current_temp_loss.item() if isinstance(current_temp_loss, torch.Tensor) else current_temp_loss)
            if current_siamese_loss is not None and current_siamese_loss != 0:
                total_siamese_loss += (current_siamese_loss.item() if isinstance(current_siamese_loss, torch.Tensor) else current_siamese_loss)
            num_batches += 1
    
    # Log quaternion predictions distribution for validation (once at the end using last batch)
    if writer is not None and last_quat_pred is not None:
        # Log histogram for each quaternion component
        writer.add_histogram('val/quat_pred/w', last_quat_pred[:, 0], global_step)
        writer.add_histogram('val/quat_pred/x', last_quat_pred[:, 1], global_step)
        writer.add_histogram('val/quat_pred/y', last_quat_pred[:, 2], global_step)
        writer.add_histogram('val/quat_pred/z', last_quat_pred[:, 3], global_step)
        # Log full quaternion norm
        quat_norms = torch.norm(last_quat_pred, dim=-1)
        writer.add_histogram('val/quat_pred/norm', quat_norms, global_step)
        writer.add_scalar('val/quat_pred/mean_norm', quat_norms.mean().item(), global_step)
    
    metrics = {
        "loss": total_loss / num_batches,
        "recon_loss": total_recon_loss / num_batches,
        "siamese_loss": total_siamese_loss / num_batches,
        "num_batches": num_batches,
    }
    
    # Add optional loss components only if they were computed
    if total_quat_loss > 0:
        metrics["quat_loss"] = total_quat_loss / num_batches
    if total_emb_loss > 0:
        metrics["dis_loss"] = total_emb_loss / num_batches
    if total_temp_loss > 0:
        metrics["temp_loss"] = total_temp_loss / num_batches
    
    return metrics


def train_one_epoch_MAEOurs_Multiple(model, train_loader, optimizer, criterion, device, args, writer=None, global_step=0):
    model.train()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_temp_loss = 0.0
    total_siamese_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    # For gradient monitoring
    gradient_norms = {}
    
    for batch_idx, batch in enumerate(train_loader):
        x_orig, x_rotated, quaternion, label, pid = batch
        x_orig     = x_orig.to(device)      # (B, 6, T)
        x_rotated_ours = {}
        for key, tensor in x_rotated.items():
            x_rotated_ours[key] = tensor.to(device).permute(0,2,1).unsqueeze(1)

        quaternion = quaternion.to(device)  # (B, 4) - ground truth rotation

        
        
        optimizer.zero_grad()



        
        # Forward pass
        # x_rotated_transformed = x_rotated.permute(0,2,1).unsqueeze(1)  # (B, 1, T, S)
        x_orig_transformed = x_orig.permute(0,2,1).unsqueeze(1)        # (B, 1, T, S)
        
        outputs_1 = model(x_rotated_ours, x_orig_transformed,x_orig_transformed,  quat_target=quaternion.squeeze(-1))

        
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        

        # Total loss and individual components
        loss = outputs_1['loss'] # + content_cosine_loss(z_recon_1, z_recon_2)
        current_recon_loss = outputs_1.get('recon_loss', 0.0)
        current_quat_loss  = outputs_1.get('quat_loss', 0.0)
        current_dis_loss   = outputs_1.get('dis_loss', 0.0)
        current_siamese_loss = outputs_1.get('siamese_loss', 0.0)
        current_temp_loss  = outputs_1.get('temp_loss', 0.0)
        quat_pred = outputs_1.get('quat_pred', None)
        
        # Log quaternion predictions distribution to TensorBoard
        if writer is not None and quat_pred is not None and batch_idx % 10 == 0:
            current_step = global_step + batch_idx
            # Log histogram for each quaternion component
            writer.add_histogram('/train/quat_pred/w', quat_pred[:, 0], current_step)
            writer.add_histogram('/train/quat_pred/x', quat_pred[:, 1], current_step)
            writer.add_histogram('/train/quat_pred/y', quat_pred[:, 2], current_step)
            writer.add_histogram('/train/quat_pred/z', quat_pred[:, 3], current_step)
            # Log full quaternion norm (should be ~1.0 since they're normalized)
            quat_norms = torch.norm(quat_pred, dim=-1)
            writer.add_histogram('/train/quat_pred/norm', quat_norms, current_step)
            writer.add_scalar('/train/quat_pred/mean_norm', quat_norms.mean().item(), current_step)
        
        loss.backward()
        
        # Compute gradient norms for TensorBoard
        total_grad_norm = 0.0
        if writer is not None:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.data.norm(2).item()
                    total_grad_norm += grad_norm ** 2
                    module_name = name.split('.')[0] if '.' in name else name
                    if module_name not in gradient_norms:
                        gradient_norms[module_name] = []
                    gradient_norms[module_name].append(grad_norm)
            
            total_grad_norm = total_grad_norm ** 0.5
            
            # Log total gradient norm every batch
            if batch_idx % 10 == 0:
                current_step = global_step + batch_idx
                writer.add_scalar('gradients/total_norm', total_grad_norm, current_step)
                
                # Detect gradient explosion (simple threshold)
                if total_grad_norm > 10.0:
                    writer.add_scalar('gradients/explosion_detected', 1.0, current_step)
                else:
                    writer.add_scalar('gradients/explosion_detected', 0.0, current_step)
        
        optimizer.step()
        
        # Log per-batch metrics to TensorBoard
        if writer is not None and batch_idx % 10 == 0:  # Log every 10 batches
            current_step = global_step + batch_idx
            writer.add_scalar('batch/loss', loss.item(), current_step)
            writer.add_scalar('batch/recon_loss', current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss, current_step)
            if current_quat_loss is not None and current_quat_loss != 0:
                writer.add_scalar('batch/quat_loss', current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss, current_step)
            if current_dis_loss is not None and current_dis_loss != 0:
                writer.add_scalar('batch/dis_loss', current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss, current_step)
            if current_siamese_loss is not None and current_siamese_loss != 0:
                writer.add_scalar('batch/siamese_loss', current_siamese_loss.item() if isinstance(current_siamese_loss, torch.Tensor) else current_siamese_loss, current_step)
            
            # Log learning rate
            current_lr = optimizer.param_groups[0]['lr']
            writer.add_scalar('batch/learning_rate', current_lr, current_step)
        
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += (current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss)
        if current_quat_loss is not None and current_quat_loss != 0:
            total_quat_loss += (current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss)
        if current_dis_loss is not None and current_dis_loss != 0:
            total_emb_loss += (current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss)
        if current_temp_loss is not None and current_temp_loss != 0:
            total_temp_loss += (current_temp_loss.item() if isinstance(current_temp_loss, torch.Tensor) else current_temp_loss)
        if current_siamese_loss is not None and current_siamese_loss != 0:
            total_siamese_loss += (current_siamese_loss.item() if isinstance(current_siamese_loss, torch.Tensor) else current_siamese_loss)
        num_batches += 1
    
    # Log average gradient norms to TensorBoard
    if writer is not None:
        for module_name, grad_list in gradient_norms.items():
            avg_grad_norm = sum(grad_list) / len(grad_list)
            writer.add_scalar(f'gradients/{module_name}', avg_grad_norm, global_step)
    
    metrics = {
        "loss": total_loss / num_batches,
        "recon_loss": total_recon_loss / num_batches,
        "siamese_loss": total_siamese_loss / num_batches,
        "num_batches": num_batches,
    }
    
    # Add optional loss components only if they were computed
    if total_quat_loss > 0:
        metrics["quat_loss"] = total_quat_loss / num_batches
    if total_emb_loss > 0:
        metrics["dis_loss"] = total_emb_loss / num_batches
    if total_temp_loss > 0:
        metrics["temp_loss"] = total_temp_loss / num_batches
    return metrics


def eval_one_epoch_MAEOurs_Multiple(model, val_loader, device, args, writer=None, global_step=0):
    model.eval()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_temp_loss = 0.0
    total_siamese_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    # Store last quat_pred for logging
    last_quat_pred = None
    
    with torch.no_grad():
        for batch in val_loader:
            x_orig, x_rotated, quaternion, label, pid = batch
            x_orig     = x_orig.to(device)      # (B, 6, T)
            x_rotated_ours = {}
            for key, tensor in x_rotated.items():
                x_rotated_ours[key] = tensor.to(device).permute(0,2,1).unsqueeze(1)
            quaternion = quaternion.to(device)  # (B, 4) - ground truth rotation
        
        
            
            # x_rotated_transformed = x_rotated.permute(0,2,1).unsqueeze(1)  # (B, 1, T, S)
            x_orig_transformed = x_orig.permute(0,2,1).unsqueeze(1)        # (B, 1, T, S)
            
            outputs_1 = model(x_rotated_ours, x_orig_transformed,x_orig_transformed,  quat_target=quaternion.squeeze(-1))

    

            # print(x_hat.shape)
            # print(x_orig.shape)
            

            # Total loss and individual components
            loss = (outputs_1['loss'])
            current_recon_loss = outputs_1.get('recon_loss', 0.0)
            current_quat_loss = outputs_1.get('quat_loss', 0.0)
            current_dis_loss = outputs_1.get('dis_loss', 0.0)
            current_temp_loss = outputs_1.get('temp_loss', 0.0)
            current_siamese_loss = outputs_1.get('siamese_loss', 0.0)
            quat_pred = outputs_1.get('quat_pred', None)
            
            # Keep the last quat_pred for logging
            if quat_pred is not None:
                last_quat_pred = quat_pred

            # Accumulate metrics
            total_loss += loss.item()
            total_recon_loss += (current_recon_loss.item() if isinstance(current_recon_loss, torch.Tensor) else current_recon_loss)
            if current_quat_loss is not None and current_quat_loss != 0:
                total_quat_loss += (current_quat_loss.item() if isinstance(current_quat_loss, torch.Tensor) else current_quat_loss)
            if current_dis_loss is not None and current_dis_loss != 0:
                total_emb_loss += (current_dis_loss.item() if isinstance(current_dis_loss, torch.Tensor) else current_dis_loss)
            if current_temp_loss is not None and current_temp_loss != 0:
                total_temp_loss += (current_temp_loss.item() if isinstance(current_temp_loss, torch.Tensor) else current_temp_loss)
            if current_siamese_loss is not None and current_siamese_loss != 0:
                total_siamese_loss += (current_siamese_loss.item() if isinstance(current_siamese_loss, torch.Tensor) else current_siamese_loss)
            num_batches += 1
    
    # Log quaternion predictions distribution for validation (once at the end using last batch)
    if writer is not None and last_quat_pred is not None:
        # Log histogram for each quaternion component
        writer.add_histogram('val/quat_pred/w', last_quat_pred[:, 0], global_step)
        writer.add_histogram('val/quat_pred/x', last_quat_pred[:, 1], global_step)
        writer.add_histogram('val/quat_pred/y', last_quat_pred[:, 2], global_step)
        writer.add_histogram('val/quat_pred/z', last_quat_pred[:, 3], global_step)
        # Log full quaternion norm
        quat_norms = torch.norm(last_quat_pred, dim=-1)
        writer.add_histogram('val/quat_pred/norm', quat_norms, global_step)
        writer.add_scalar('val/quat_pred/mean_norm', quat_norms.mean().item(), global_step)
    
    metrics = {
        "loss": total_loss / num_batches,
        "recon_loss": total_recon_loss / num_batches,
        "siamese_loss": total_siamese_loss / num_batches,
        "num_batches": num_batches,
    }
    
    # Add optional loss components only if they were computed
    if total_quat_loss > 0:
        metrics["quat_loss"] = total_quat_loss / num_batches
    if total_emb_loss > 0:
        metrics["dis_loss"] = total_emb_loss / num_batches
    if total_temp_loss > 0:
        metrics["temp_loss"] = total_temp_loss / num_batches
    
    return metrics





















def train_one_epoch_MAEvqvae(model, train_loader, optimizer, criterion, device, args):
    model.train()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    for batch in train_loader:
        x_orig, label, pid = batch
        x_orig     = x_orig.to(device)      # (B, 6, T)
        
        
        optimizer.zero_grad()
        
        # Forward pass
        recon_loss = model(x_orig.permute(0,2,1).unsqueeze(1), x_orig.permute(0,2,1).unsqueeze(1), quat_target=None)
        

        # print(x_hat.shape)
        # print(x_orig.shape)
        

        # Total loss
        loss = (recon_loss['loss'])
        
        loss.backward()
        optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += recon_loss['loss'].item()
        num_batches += 1
    
    metrics = {
        "loss": total_loss / num_batches,
        "num_batches": num_batches,
    }
    
    return metrics
import random
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO
from PIL import Image
@torch.no_grad()
def evaluate_MAEvqvae(model, val_loader, criterion, device, args, writer, epoch):
    model.eval()
    model = model.to(args.device)
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    total_recon_loss = 0.0
    total_emb_loss = 0.0
    total_quat_loss = 0.0
    total_consistency_orig_loss = 0.0
    total_consistency_recon_loss = 0.0
    total_perplexity = 0.0
    num_batches = 0
    
    

    for batch_idx, batch in enumerate(val_loader):
        x_orig, label, pid = batch
        x_orig     = x_orig.to(device)      # (B, 6, T)

        
        
        # Forward pass
        recon_loss = model(x_orig.permute(0,2,1).unsqueeze(1),x_orig.permute(0,2,1).unsqueeze(1), quat_target=None)
        
        
        # Total loss
        loss = (recon_loss['loss']
        )
        # Accumulate metrics
        total_loss += loss.item()
        total_recon_loss += recon_loss['loss'].item()
        num_batches += 1
    
    metrics = {
        "loss": total_loss / num_batches,

        "num_batches": num_batches,
    }
    
    return metrics









import torch

def check_flatten_from_views(x_all: torch.Tensor, x_flat: torch.Tensor) -> bool:
    """
    Check that x_flat corresponds to flattening x_all over (B, V_total)
    in the standard contiguous order.

    Assumes:
        x_all shape: (B, V_total, C, T)
        x_flat shape: (B * V_total, C, T)

    Returns:
        True if x_flat == x_all.contiguous().view(B * V_total, C, T)
        False otherwise.
    """
    if x_all.dim() != 4 or x_flat.dim() != 3:
        return False

    B, V_total, C, T = x_all.shape

    # Shape check first
    if x_flat.shape != (B * V_total, C, T):
        return False

    # What the flattened tensor *should* be if done in the expected order
    for b in range(B):
        for v in range(V_total):
            flat_idx = b * V_total + v
            # Compare the whole (C, T) slice
            if not torch.equal(x_all[b, v], x_flat[flat_idx]):
                return False

    # Compare element-wise
    return True



def train_one_epoch_simclr(model, train_loader, optimizer, criterion, device, args):
    model.train()
    
    # Loss weights
    lambda_quat = getattr(args, "lambda_quat", 1.0)
    lambda_consistency_orig = getattr(args, "lambda_consistency_orig", 0.5)
    lambda_consistency_recon = getattr(args, "lambda_consistency_recon", 0.5)
    
    total_loss = 0.0
    num_batches = 0
    
    effective_instances = 512                 # logical batch size you want
    instances_per_batch = args.batch_size     # what your DataLoader yields
    accum_steps = effective_instances // instances_per_batch

    total_loss = 0.0
    num_batches = 0

    optimizer.zero_grad()

    for step, batch in enumerate(train_loader):
        views, *rest = batch


        # ---- make x_all = (B, V, C, T) ----
        if isinstance(views, (list, tuple)):
            # views is [V] list, each element is (B, C, T)
            x_all = torch.stack(views, dim=1)  # (B, V, C, T)
        else:
            # sometimes custom collate may already give (B, V, C, T)
            x_all = views
            if x_all.dim() == 4 and x_all.shape[1] != 0:
                pass
            else:
                raise ValueError(f"Unexpected views shape/type: {type(views)} / {getattr(views,'shape',None)}")

        x_all = x_all.to(device, non_blocking=True)



        B, V_total, C, T = x_all.shape

        # Flatten views into batch
        x_flat = x_all.view(B * V_total, C, T)    # (B*V_total, C, T)

        # Encode all at once for this *micro-batch*
        _, z_flat = model(x_flat)                # (B*V_total, D)

        N = B * V_total
        idxs = torch.arange(N, device=z_flat.device)
        instance_ids = idxs // V_total           # (N,)

        contrastive_loss = criterion(z_flat, instance_ids)
        
        # scale for accumulation so total gradient ~= original big batch
        loss = contrastive_loss / accum_steps

        loss.backward()

        # metrics: use unscaled loss for logging
        total_loss += contrastive_loss.item()
        num_batches += 1

        # only update weights every accum_steps micro-batches
        if (step + 1) % accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

    # if the last group is incomplete and you want to handle it:
    # (optional, only if len(train_loader) is not multiple of accum_steps)
    remaining = (step + 1) % accum_steps
    if remaining != 0:
        optimizer.step()
        optimizer.zero_grad()

    metrics = {
        "loss": total_loss / num_batches,
        "num_batches": num_batches,
    }
        
    return metrics
import random
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO
from PIL import Image
@torch.no_grad()
def evaluate_simclr(model, val_loader, criterion, device, args, writer, epoch):
    model.eval()
    model = model.to(args.device)
    
    
    total_loss = 0.0
    num_batches = 0
    
    

    for batch_idx, batch in enumerate(val_loader):
        views, *rest = batch


        # ---- make x_all = (B, V, C, T) ----
        if isinstance(views, (list, tuple)):
            # views is [V] list, each element is (B, C, T)
            x_all = torch.stack(views, dim=1)  # (B, V, C, T)
        else:
            # sometimes custom collate may already give (B, V, C, T)
            x_all = views
            if x_all.dim() == 4 and x_all.shape[1] != 0:
                pass
            else:
                raise ValueError(f"Unexpected views shape/type: {type(views)} / {getattr(views,'shape',None)}")

        x_all = x_all.to(device, non_blocking=True)

        B, V_total, C, T = x_all.shape

		# Flatten views into batch
        x_flat = x_all.view(B * V_total, C, T)  # (B*V_total, C, T)

		# Encode all at once
        _, z_flat = model(x_flat)               # (B*V_total, D)
        
        N = B * V_total
        idxs = torch.arange(N, device=z_flat.device)
        instance_ids = idxs // V_total    # (N,)

        # print(x_hat.shape)
        # print(x_orig.shape)
        
        # 1. Reconstruction loss: decoded output vs original
        contrastive_loss = criterion(z_flat, instance_ids)
        
        # Total loss
        loss = (contrastive_loss)
        # Accumulate metrics
        total_loss += loss.item()
        num_batches += 1
        # Log grid of signals to TensorBoard (once per validation)
    
    metrics = {
        "loss": total_loss / num_batches,
        "num_batches": num_batches,
    }
    
    return metrics


import torch
import torch.nn as nn

def L2_regularization(model, lambda_l2):
    l2_reg = torch.tensor(0., device=next(model.parameters()).device)
    for param in model.parameters():
        l2_reg += torch.norm(param, p=2) ** 2
    return lambda_l2 * l2_reg


def train_one_epoch_tpn_multitask(model, train_loader, optimizer, device):
    """
    Train one epoch of the TPN-style multi-task transformation prediction.

    Assumes:
      - train_loader yields: x_dict, labels, pids
          x_dict: dict[str, Tensor] with keys "original" and each transform name
                  each tensor of shape (B, C, T)
      - model: TransformPredictionModel with heads for each transform (no "original" head)
    """
    model.train()
    bce = nn.BCEWithLogitsLoss()

    running_loss = 0.0
    num_batches = 0


    for batch in train_loader:
        # batch is: dict[task_name] -> {"original": (b,C,T), "transformed": (b,C,T), ...}

        optimizer.zero_grad(set_to_none=True)

        inputs_cat = {}      # task_name -> (2b, C, T)
        targets_dict = {}    # task_name -> (2b, 1)

        # Build per-task input/targets from the collated structure
        for task_name, d in batch.items():
            sample  = d["x"].to(device, non_blocking=True)      # (b, C, T)
            label = d["y"].to(device, non_blocking=True)   # (b, C, T)

            inputs_cat[task_name]  = sample  # (2b, C, T)
            targets_dict[task_name] = label     # (2b, 1)

        # Forward once: model expects dict[task] -> tensor
        logits_dict = model(inputs_cat)  # dict[task] -> (2b, 1)

        # Loss: average over tasks that are present in THIS batch
        task_losses = []
        for task_name, logits in logits_dict.items():
            task_losses.append(bce(logits, targets_dict[task_name]))

        total_loss = torch.stack(task_losses).mean()
        total_loss.backward()
        optimizer.step()


        running_loss += total_loss.item()
        num_batches += 1

    epoch_train_loss = running_loss / num_batches
    metrics = {
        "loss": epoch_train_loss,
    }
    return metrics

from collections import defaultdict

@torch.no_grad()
def evaluate_tpn_multitask(model, val_loader, device):
    """
    Evaluation for TPN-style multi-task transform prediction.

    val_loader must yield batches like:
      batch = dict[task_name] -> {
          "original": (b,C,T),
          "transformed": (b,C,T),
          ...
      }
    """
    model.eval()
    bce = nn.BCEWithLogitsLoss()

    running_loss = 0.0
    num_batches = 0

    correct_per_task = defaultdict(int)
    total_per_task = defaultdict(int)

    for batch in val_loader:
        inputs_cat = {}      # task_name -> (2b, C, T)
        targets_dict = {}    # task_name -> (2b, 1)

        # Build per-task inputs/targets
        # Build per-task input/targets from the collated structure
        for task_name, d in batch.items():
            sample  = d["x"].to(device, non_blocking=True)      # (b, C, T)
            label = d["y"].to(device, non_blocking=True)   # (b, C, T)

            inputs_cat[task_name]  = sample  # (2b, C, T)
            targets_dict[task_name] = label     # (2b, 1)

        # Forward once: model expects dict[task] -> tensor
        logits_dict = model(inputs_cat)  # dict[task] -> (2b, 1)


        # Loss + accuracy
        task_losses = []
        for task_name, logits in logits_dict.items():
            targets = targets_dict[task_name]  # (2b, 1)

            # loss
            task_losses.append(bce(logits, targets))

            # accuracy
            preds = (logits >= 0).to(targets.dtype)  # threshold at 0 logit
            correct = (preds == targets).sum().item()
            total = targets.numel()

            correct_per_task[task_name] += int(correct)
            total_per_task[task_name] += int(total)

        total_loss = torch.stack(task_losses).mean()

        running_loss += float(total_loss.item())
        num_batches += 1

    val_loss = running_loss / max(1, num_batches)

    # per-task acc
    acc_per_task = {
        name: (correct_per_task[name] / total_per_task[name]) if total_per_task[name] > 0 else 0.0
        for name in total_per_task.keys()
    }

    # macro acc (mean over tasks)
    acc_macro = (sum(acc_per_task.values()) / len(acc_per_task)) if acc_per_task else 0.0

    metrics = {"loss": val_loss, "acc_macro": acc_macro}
    for name, acc in acc_per_task.items():
        metrics[f"acc_{name}"] = acc

    return metrics