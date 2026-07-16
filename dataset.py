import os
import rasterio
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_transforms(is_train=True, size=256):
    """
    Augmentation pipeline composing various transformations.
    """
    if is_train:
        return A.Compose([
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=(0.5,), std=(0.5,)), # For GANs, scale to [-1, 1]
            ToTensorV2()
        ], additional_targets={'image0': 'image'}) 
        # image = RGB, image0 = IR
    else:
        return A.Compose([
            A.Resize(size, size),
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2()
        ], additional_targets={'image0': 'image'})

class IRRGBDataset(Dataset):
    def __init__(self, ir_dir, rgb_dir, transforms=None):
        self.ir_dir = ir_dir
        self.rgb_dir = rgb_dir
        ir_list = [f for f in os.listdir(ir_dir) if f.lower().endswith(('.tif', '.png', '.jpg', '.jpeg'))]
        rgb_list = [f for f in os.listdir(rgb_dir) if f.lower().endswith(('.tif', '.png', '.jpg', '.jpeg'))]
        
        ir_dict = {os.path.splitext(f)[0]: f for f in ir_list}
        rgb_dict = {os.path.splitext(f)[0]: f for f in rgb_list}
        
        common_basenames = sorted(list(set(ir_dict.keys()) & set(rgb_dict.keys())), key=lambda x: int(x) if x.isdigit() else x)
        
        self.ir_files = [ir_dict[b] for b in common_basenames]
        self.rgb_files = [rgb_dict[b] for b in common_basenames]
        
        print(f"Found {len(common_basenames)} IR-RGB pairs:")
        for ir_f, rgb_f in zip(self.ir_files, self.rgb_files):
            print(f"{ir_f} -> {rgb_f}")

        assert len(self.ir_files) > 0, "No matching IR and RGB images found"
        self.transforms = transforms

    def __len__(self):
        return len(self.ir_files)

    def __getitem__(self, idx):
        ir_path = os.path.join(self.ir_dir, self.ir_files[idx])
        rgb_path = os.path.join(self.rgb_dir, self.rgb_files[idx])

        # Read using rasterio
        with rasterio.open(ir_path) as src:
            ir_img = src.read(1) # shape: (H, W), assuming single channel IR
            # Ensure shape is (H, W, 1) for albumentations
            if len(ir_img.shape) == 2:
                ir_img = np.expand_dims(ir_img, axis=-1)

        with rasterio.open(rgb_path) as src:
            # rasterio reads as (C, H, W). Albumentations expects (H, W, C)
            rgb_img = src.read()
            rgb_img = np.transpose(rgb_img, (1, 2, 0))

        # Convert to uint8 if necessary (assuming 8-bit images for color jittering, etc.)
        if rgb_img.dtype != np.uint8:
            rgb_img = rgb_img.astype(np.float32)
        if ir_img.dtype != np.uint8:
             ir_img = ir_img.astype(np.float32)

        if self.transforms:
            # albumentations expects uint8 or float32. ColorJitter requires uint8 or float32.
            # We pass rgb_img as 'image' and ir_img as 'image0' to apply geometric transforms to both.
            # Color transformations will only apply to 'image' (RGB) by default in Albumentations.
            # Wait, we probably don't want color jitter on IR. 
            # The additional_targets maps 'image0' to 'image', meaning it treats 'image0' like an image 
            # for geometric transforms, but color transforms might apply to it too.
            # Albumentations ColorJitter only applies to 'image', not 'image0' unless specified. 
            # Let's just apply to both by using the standard pipeline. 
            augmented = self.transforms(image=rgb_img, image0=ir_img)
            rgb_tensor = augmented['image']
            ir_tensor = augmented['image0']
        else:
            # Fallback
            rgb_tensor = torch.from_numpy(rgb_img.transpose(2, 0, 1)).float() / 255.0
            rgb_tensor = (rgb_tensor - 0.5) / 0.5
            ir_tensor = torch.from_numpy(ir_img.transpose(2, 0, 1)).float() / 255.0
            ir_tensor = (ir_tensor - 0.5) / 0.5

        return ir_tensor, rgb_tensor
