import os
import random
import numpy as np
import torch

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def auto_val_split(ir_dir, rgb_dir, val_fraction=0.15, seed=42):
    """
    Returns a split of train/val filenames without moving them on disk.
    Returns (train_basenames, val_basenames)
    """
    ir_list = [f for f in os.listdir(ir_dir) if f.lower().endswith(('.tif', '.png', '.jpg', '.jpeg'))]
    rgb_list = [f for f in os.listdir(rgb_dir) if f.lower().endswith(('.tif', '.png', '.jpg', '.jpeg'))]
    
    ir_basenames = {os.path.splitext(f)[0] for f in ir_list}
    rgb_basenames = {os.path.splitext(f)[0] for f in rgb_list}
    
    common_basenames = sorted(list(ir_basenames & rgb_basenames))
    
    # Deterministic split
    rng = random.Random(seed)
    rng.shuffle(common_basenames)
    
    val_size = max(1, int(len(common_basenames) * val_fraction))
    if len(common_basenames) <= 1:
        val_size = 0 # Cannot split if 1 or 0 samples
        
    val_basenames = common_basenames[:val_size]
    train_basenames = common_basenames[val_size:]
    
    return train_basenames, val_basenames

class EMA:
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().to(param.device)
                
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
                
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
                
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}

class CheckpointManager:
    def __init__(self, checkpoint_dir):
        self.dir = checkpoint_dir
        os.makedirs(self.dir, exist_ok=True)
        
    def save_checkpoint(self, state, is_best, filename='last.ckpt'):
        path = os.path.join(self.dir, filename)
        torch.save(state, path)
        if is_best:
            best_path = os.path.join(self.dir, 'best_generator_ema.pth')
            # For the best model, we just want to save the state dict of the generator (EMA)
            if 'netG_ema_state_dict' in state and state['netG_ema_state_dict'] is not None:
                torch.save(state['netG_ema_state_dict'], best_path)
            else:
                torch.save(state['netG_state_dict'], best_path)
                
    def load_checkpoint(self, path, netG, netD, optG, optD, scaler=None, ema=None):
        if not os.path.isfile(path):
            print(f"=> No checkpoint found at '{path}'")
            return 0, 0, float('-inf') # epoch, stage, best_val_ssim
            
        print(f"=> Loading checkpoint '{path}'")
        state = torch.load(path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
        
        netG.load_state_dict(state['netG_state_dict'])
        netD.load_state_dict(state['netD_state_dict'])
        optG.load_state_dict(state['optG_state_dict'])
        optD.load_state_dict(state['optD_state_dict'])
        
        if scaler and 'scaler_state_dict' in state and state['scaler_state_dict']:
            scaler.load_state_dict(state['scaler_state_dict'])
            
        if ema and 'ema_shadow' in state and state['ema_shadow']:
            ema.shadow = state['ema_shadow']
            
        return state.get('epoch', 0), state.get('stage', 0), state.get('best_val_ssim', float('-inf'))
