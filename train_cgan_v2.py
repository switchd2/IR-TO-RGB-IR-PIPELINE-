import os
import json
import yaml
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from dataset import IRRGBDataset, get_transforms
from models import Generator, MultiScaleDiscriminator
from losses import VGGLoss, SSIMLoss, compute_gradient_penalty, generator_wgan_loss, discriminator_wgan_loss
from utils import seed_everything, auto_val_split, EMA, CheckpointManager
from metrics import eval_val_set
import matplotlib.pyplot as plt

def save_sample(ir, real_rgb, fake_rgb, epoch, stage, save_dir='samples'):
    os.makedirs(save_dir, exist_ok=True)
    ir = (ir[0].cpu().detach() + 1) / 2
    real_rgb = (real_rgb[0].cpu().detach() + 1) / 2
    fake_rgb = (fake_rgb[0].cpu().detach() + 1) / 2
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(ir.squeeze(), cmap='gray')
    axes[0].set_title('Input IR')
    axes[0].axis('off')
    axes[1].imshow(fake_rgb.permute(1, 2, 0).clip(0, 1))
    axes[1].set_title('Fake RGB')
    axes[1].axis('off')
    axes[2].imshow(real_rgb.permute(1, 2, 0).clip(0, 1))
    axes[2].set_title('Real RGB')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'stage{stage}_epoch{epoch}.png'))
    plt.close()

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    
    config = load_config(args.config)
    seed_everything(config['data']['seed'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Initialize models
    netG = Generator(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        depth=config['model']['depth']
    ).to(device)
    
    netD = MultiScaleDiscriminator().to(device)
    
    # Optimizers
    optG = optim.Adam(netG.parameters(), lr=float(config['optim']['lr']), betas=tuple(config['optim']['betas']))
    optD = optim.Adam(netD.parameters(), lr=float(config['optim']['lr']), betas=tuple(config['optim']['betas']))
    
    # AMP
    scaler = GradScaler(enabled=config['amp']['enabled'])
    
    # EMA
    ema = EMA(netG, decay=config['ema']['decay']) if config['ema']['enabled'] else None
    if ema:
        ema.register()
        
    # Checkpointing
    chkpt_mgr = CheckpointManager(config['checkpoint']['dir'])
    
    start_epoch = 0
    start_stage = 0
    best_val_ssim = float('-inf')
    
    if args.resume:
        start_epoch, start_stage, best_val_ssim = chkpt_mgr.load_checkpoint(
            args.resume, netG, netD, optG, optD, scaler, ema
        )
        print(f"Resuming from stage {start_stage}, epoch {start_epoch}, best ssim: {best_val_ssim:.4f}")
        
    # Data splitting
    ir_dir = config['data']['ir_dir']
    rgb_dir = config['data']['rgb_dir']
    os.makedirs(ir_dir, exist_ok=True)
    os.makedirs(rgb_dir, exist_ok=True)
    
    train_bases, val_bases = auto_val_split(ir_dir, rgb_dir, val_fraction=config['data']['val_split'], seed=config['data']['seed'])
    print(f"Data split: {len(train_bases)} train, {len(val_bases)} val")
    
    # Loss functions
    criterion_L1 = torch.nn.L1Loss().to(device)
    criterion_VGG = VGGLoss(device).to(device)
    criterion_SSIM = SSIMLoss().to(device)
    
    lam_l1 = config['loss']['lambda_l1']
    lam_vgg = config['loss']['lambda_vgg']
    lam_ssim = config['loss']['lambda_ssim']
    lam_gp = config['loss']['lambda_gp']
    n_critic = config['optim']['n_critic']
    
    # History
    loss_history = {'G_loss': [], 'D_loss': [], 'L1_loss': [], 'VGG_loss': [], 'SSIM_loss': []}
    metrics_history = {'psnr': [], 'ssim': []}
    
    if os.path.exists('loss_history.json'):
        with open('loss_history.json', 'r') as f:
            loss_history = json.load(f)
    if os.path.exists('metrics_history.json'):
        with open('metrics_history.json', 'r') as f:
            metrics_history = json.load(f)
            
    early_stop_patience = config['early_stopping']['patience']
    early_stop_delta = config['early_stopping']['min_delta']
    patience_counter = 0
    
    for stage_idx, stage_cfg in enumerate(config['stages']):
        if stage_idx < start_stage:
            continue
            
        res = stage_cfg['resolution']
        epochs = stage_cfg['epochs']
        print(f"\n--- Starting Stage {stage_idx}: Resolution {res}x{res} for {epochs} epochs ---")
        
        # Load dataset
        train_transforms = get_transforms(is_train=True, size=res)
        val_transforms = get_transforms(is_train=False, size=res)
        
        full_dataset_train = IRRGBDataset(ir_dir, rgb_dir, transforms=train_transforms)
        full_dataset_val = IRRGBDataset(ir_dir, rgb_dir, transforms=val_transforms)
        
        train_indices = [i for i, f in enumerate(full_dataset_train.ir_files) if os.path.splitext(f)[0] in train_bases]
        val_indices = [i for i, f in enumerate(full_dataset_val.ir_files) if os.path.splitext(f)[0] in val_bases]
        
        train_dataset = Subset(full_dataset_train, train_indices)
        val_dataset = Subset(full_dataset_val, val_indices)
        
        if len(train_dataset) == 0:
            print("Dataset empty. Skipping.")
            continue
            
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2) if len(val_dataset) > 0 else None
        
        epoch_start = start_epoch + 1 if stage_idx == start_stage else 1
        start_epoch = 0 # reset for next stage
        
        for epoch in range(epoch_start, epochs + 1):
            netG.train()
            netD.train()
            
            epoch_g_loss = 0.0
            epoch_d_loss = 0.0
            epoch_l1 = 0.0
            epoch_vgg = 0.0
            epoch_ssim = 0.0
            
            pbar = tqdm(train_loader, desc=f"Stage {stage_idx} Epoch {epoch}/{epochs}")
            for batch_idx, (ir, rgb) in enumerate(pbar):
                ir = ir.to(device)
                rgb = rgb.to(device)
                
                # --- Train Discriminator ---
                optD.zero_grad()
                with autocast(enabled=config['amp']['enabled']):
                    fake_rgb = netG(ir)
                    fake_input = torch.cat((ir, fake_rgb.detach()), 1)
                    real_input = torch.cat((ir, rgb), 1)
                    
                    pred_fake = netD(fake_input)
                    pred_real = netD(real_input)
                    
                    loss_D_wgan = discriminator_wgan_loss(pred_real, pred_fake)
                    gp = compute_gradient_penalty(netD, real_input, fake_input, device)
                    loss_D = loss_D_wgan + lam_gp * gp
                    
                scaler.scale(loss_D).backward()
                scaler.step(optD)
                scaler.update()
                
                epoch_d_loss += loss_D.item()
                
                # --- Train Generator ---
                loss_G = torch.tensor(0.0)
                if batch_idx % n_critic == 0:
                    optG.zero_grad()
                    with autocast(enabled=config['amp']['enabled']):
                        fake_input_G = torch.cat((ir, fake_rgb), 1)
                        pred_fake_G = netD(fake_input_G)
                        
                        loss_G_wgan = generator_wgan_loss(pred_fake_G)
                        loss_l1 = criterion_L1(fake_rgb, rgb) * lam_l1
                        loss_vgg = criterion_VGG(fake_rgb, rgb) * lam_vgg
                        loss_ssim = criterion_SSIM(fake_rgb, rgb) * lam_ssim
                        
                        loss_G = loss_G_wgan + loss_l1 + loss_vgg + loss_ssim
                        
                    scaler.scale(loss_G).backward()
                    scaler.step(optG)
                    scaler.update()
                    
                    if ema:
                        ema.update()
                        
                    epoch_g_loss += loss_G.item()
                    epoch_l1 += loss_l1.item()
                    epoch_vgg += loss_vgg.item()
                    epoch_ssim += loss_ssim.item()
                    
                pbar.set_postfix({'D': f"{loss_D.item():.3f}", 'G': f"{loss_G.item():.3f}"})
                
            # Epoch End
            g_updates = max(1, len(train_loader) // n_critic)
            d_updates = len(train_loader)
            
            loss_history['D_loss'].append(epoch_d_loss / d_updates)
            loss_history['G_loss'].append(epoch_g_loss / g_updates)
            loss_history['L1_loss'].append(epoch_l1 / g_updates)
            loss_history['VGG_loss'].append(epoch_vgg / g_updates)
            loss_history['SSIM_loss'].append(epoch_ssim / g_updates)
            
            with open('loss_history.json', 'w') as f:
                json.dump(loss_history, f)
                
            # Sample saving
            if epoch % config['logging']['sample_every'] == 0 or epoch == 1:
                netG.eval()
                if ema:
                    ema.apply_shadow()
                with torch.no_grad():
                    save_sample(ir, rgb, fake_rgb, epoch, stage_idx)
                if ema:
                    ema.restore()
                    
            # Validation & Checkpointing
            if val_loader and epoch % config['logging']['metrics_every'] == 0:
                if ema:
                    ema.apply_shadow()
                
                val_metrics = eval_val_set(netG, val_loader, device)
                
                if ema:
                    ema.restore()
                    
                metrics_history['psnr'].append(val_metrics['psnr'])
                metrics_history['ssim'].append(val_metrics['ssim'])
                with open('metrics_history.json', 'w') as f:
                    json.dump(metrics_history, f)
                    
                print(f"Val PSNR: {val_metrics['psnr']:.2f} | Val SSIM: {val_metrics['ssim']:.4f}")
                
                is_best = val_metrics['ssim'] > (best_val_ssim + early_stop_delta)
                if is_best:
                    best_val_ssim = val_metrics['ssim']
                    patience_counter = 0
                else:
                    patience_counter += 1
                    
                state = {
                    'epoch': epoch,
                    'stage': stage_idx,
                    'netG_state_dict': netG.state_dict(),
                    'netD_state_dict': netD.state_dict(),
                    'optG_state_dict': optG.state_dict(),
                    'optD_state_dict': optD.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'ema_shadow': ema.shadow if ema else None,
                    'best_val_ssim': best_val_ssim
                }
                
                if ema:
                    ema.apply_shadow()
                    state['netG_ema_state_dict'] = netG.state_dict()
                    ema.restore()
                else:
                    state['netG_ema_state_dict'] = None
                    
                chkpt_mgr.save_checkpoint(state, is_best=is_best)
                
                if config['early_stopping']['enabled'] and patience_counter >= early_stop_patience:
                    print(f"Early stopping triggered after {patience_counter} epochs without improvement.")
                    return
            else:
                if epoch % config['checkpoint']['save_every'] == 0:
                    state = {
                        'epoch': epoch,
                        'stage': stage_idx,
                        'netG_state_dict': netG.state_dict(),
                        'netD_state_dict': netD.state_dict(),
                        'optG_state_dict': optG.state_dict(),
                        'optD_state_dict': optD.state_dict(),
                        'scaler_state_dict': scaler.state_dict(),
                        'ema_shadow': ema.shadow if ema else None,
                        'best_val_ssim': best_val_ssim,
                        'netG_ema_state_dict': None
                    }
                    if ema:
                        ema.apply_shadow()
                        state['netG_ema_state_dict'] = netG.state_dict()
                        ema.restore()
                    chkpt_mgr.save_checkpoint(state, is_best=False)

if __name__ == '__main__':
    main()
