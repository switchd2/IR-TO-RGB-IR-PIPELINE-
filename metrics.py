import torch
import math
from losses import SSIMLoss

_ssim_module = SSIMLoss()

def compute_psnr(pred, target):
    pred = (pred + 1.0) / 2.0
    target = (target + 1.0) / 2.0
    
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return 100.0
    
    psnr = 20 * math.log10(1.0 / math.sqrt(mse))
    return psnr

def eval_val_set(netG, val_loader, device):
    netG.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    num_batches = 0
    
    global _ssim_module
    _ssim_module = _ssim_module.to(device)
    
    with torch.no_grad():
        for ir, rgb in val_loader:
            ir = ir.to(device)
            rgb = rgb.to(device)
            
            fake_rgb = netG(ir)
            
            # psnr
            total_psnr += compute_psnr(fake_rgb, rgb)
            
            # ssim
            loss_val = _ssim_module(fake_rgb, rgb).item()
            total_ssim += (1.0 - loss_val)
            
            num_batches += 1
            
    if num_batches == 0:
        return {'psnr': 0.0, 'ssim': 0.0}
        
    return {
        'psnr': total_psnr / num_batches,
        'ssim': total_ssim / num_batches
    }
