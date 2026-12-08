# Copyright (c) ByteDance, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from pprint import pformat
import torch
import sys

def lr_wd_annealing(optimizer, peak_lr, wd, wd_end, cur_it, wp_it, max_it):
    wp_it = round(wp_it)
    if cur_it < wp_it:
        cur_lr = 0.005 * peak_lr + 0.995 * peak_lr * cur_it / wp_it
    else:
        ratio = (cur_it - wp_it) / (max_it - 1 - wp_it)
        cur_lr = 0.001 * peak_lr + 0.999 * peak_lr * (0.5 + 0.5 * math.cos(math.pi * ratio))
    
    ratio = cur_it / (max_it - 1)
    cur_wd = wd_end + (wd - wd_end) * (0.5 + 0.5 * math.cos(math.pi * ratio))
    
    min_lr, max_lr = cur_lr, cur_lr
    min_wd, max_wd = cur_wd, cur_wd
    for param_group in optimizer.param_groups:
        scaled_lr = param_group['lr'] = cur_lr * param_group.get('lr_scale', 1)  # 'lr_scale' could be assigned
        min_lr, max_lr = min(min_lr, scaled_lr), max(max_lr, scaled_lr)
        scaled_wd = param_group['weight_decay'] = cur_wd * param_group.get('weight_decay_scale', 1)  # 'weight_decay_scale' could be assigned
        min_wd, max_wd = min(min_wd, scaled_wd), max(max_wd, scaled_wd)
    return min_lr, max_lr, min_wd, max_wd


def get_param_groups(model, nowd_keys=()):
    para_groups, para_groups_dbg = {}, {}
    
    for name, para in model.named_parameters():
        if not para.requires_grad:
            continue  # frozen weights
        if len(para.shape) == 1 or name.endswith('.bias') or any(k in name for k in nowd_keys):
            wd_scale, group_name = 0., 'no_decay'
        else:
            wd_scale, group_name = 1., 'decay'
        
        if group_name not in para_groups:
            para_groups[group_name] = {'params': [], 'weight_decay_scale': wd_scale, 'lr_scale': 1.}
            para_groups_dbg[group_name] = {'params': [], 'weight_decay_scale': wd_scale, 'lr_scale': 1.}
        para_groups[group_name]['params'].append(para)
        para_groups_dbg[group_name]['params'].append(name)
    
    for g in para_groups_dbg.values():
        g['params'] = pformat(', '.join(g['params']), width=200)
    
    print(f'[get_ft_param_groups] param groups = \n{pformat(para_groups_dbg, indent=2, width=250)}\n')
    return list(para_groups.values())



# Training function exactly as in pretrain/main.py: pre_train_one_ep
def pre_train_one_epoch(ep, args_dict, dataloader, model, optimizer):
    """
    Simplified version of pre_train_one_ep from pretrain/main.py
    Args_dict should contain: lr, wd, wde, wp_ep, ep, clip
    """
    model.train()
    
    total_loss = 0
    num_batches = len(dataloader)
    
    for it, (inp, *rest) in enumerate(dataloader):
        # adjust lr and wd (simplified - using constant lr for now)
        # In the original code, they use lr_wd_annealing here
        for param_group in optimizer.param_groups:
            param_group['lr'] = args_dict['lr']
            param_group['weight_decay'] = args_dict['wd']
        
        # forward and backward
        inp = inp.cuda().float() if torch.cuda.is_available() else inp.float()
        
        # Add channel dimension: (batch, 128, 6) -> (batch, 1, 6, 128)
        inp = inp.unsqueeze(1)
        inp = inp.permute(0, 1, 3, 2)  # (batch, 1,6, 128)
        
        # MaskCAE.forward (exactly as in their code)
        loss = model(inp, active_b1fs=None, vis=False)
        
        optimizer.zero_grad()
        loss.backward()
        
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f'Loss is {loss_value}, stopping training!', flush=True)
            sys.exit(-1)
        
        # optimize (with gradient clipping if specified)
        if args_dict.get('clip', 0) > 0:
            params_req_grad = [p for p in model.parameters() if p.requires_grad]
            grad_norm = torch.nn.utils.clip_grad_norm_(params_req_grad, args_dict['clip']).item()
        
        optimizer.step()
        
        total_loss += loss_value
        
        # Log every 10 batches
        if it % 10 == 0:
            print(f"[Epoch {ep}] Batch {it}/{num_batches}, Loss: {loss_value:.4f}")
    
    avg_loss = total_loss / num_batches
    return {'loss': avg_loss}



# Training function exactly as in pretrain/main.py: pre_train_one_ep
def pre_eval_one_epoch(ep, args_dict, dataloader, model):
    """
    Simplified version of pre_train_one_ep from pretrain/main.py
    Args_dict should contain: lr, wd, wde, wp_ep, ep, clip
    """
    model.eval()
    
    total_loss = 0
    num_batches = len(dataloader)
    
    for it, (inp, *rest) in enumerate(dataloader):
       
        # forward and backward
        inp = inp.cuda().float() if torch.cuda.is_available() else inp.float()
        
        # Add channel dimension: (batch, 128, 6) -> (batch, 1, 128, 6)
        inp = inp.unsqueeze(1)
        inp = inp.permute(0, 1, 3, 2)  # (batch, 1,6, 128)

        # MaskCAE.forward (exactly as in their code)
        loss = model(inp, active_b1fs=None, vis=False)
        
        
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f'Loss is {loss_value}, stopping training!', flush=True)
            sys.exit(-1)
        
        # optimize (with gradient clipping if specified)
        if args_dict.get('clip', 0) > 0:
            params_req_grad = [p for p in model.parameters() if p.requires_grad]
            grad_norm = torch.nn.utils.clip_grad_norm_(params_req_grad, args_dict['clip']).item()
                
        total_loss += loss_value
        
        # Log every 10 batches
        if it % 10 == 0:
            print(f"[Epoch {ep}] Batch {it}/{num_batches}, Loss: {loss_value:.4f}")
    
    avg_loss = total_loss / num_batches
    return {'loss': avg_loss}