import os
import argparse
import yaml
import torch
import numpy as np
import rasterio
from models import Generator

def load_config(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    return None

def create_cosine_window(window_size):
    """
    Creates a 2D cosine window for blending overlapping tiles.
    """
    window_1d = np.hanning(window_size)
    window_2d = np.outer(window_1d, window_1d)
    return window_2d

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='Path to input IR image')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to generator checkpoint')
    parser.add_argument('--output', type=str, default='result_tiled.tif', help='Path to output RGB image')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file for tile settings')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load config for tile size and overlap
    config = load_config(args.config)
    if config and 'tile_inference' in config:
        tile_size = config['tile_inference'].get('tile_size', 512)
        overlap = config['tile_inference'].get('overlap', 64)
    else:
        tile_size = 512
        overlap = 64
        
    stride = tile_size - overlap
    print(f"Tile size: {tile_size}x{tile_size}, Overlap: {overlap}, Stride: {stride}")
    
    # Load model
    netG = Generator().to(device)
    netG.load_state_dict(torch.load(args.checkpoint, map_location=device))
    netG.eval()
    
    # Precompute cosine window
    window_2d = create_cosine_window(tile_size)
    window_2d = np.expand_dims(window_2d, axis=-1) # (H, W, 1)
    
    with rasterio.open(args.input) as src:
        meta = src.meta.copy()
        width = src.width
        height = src.height
        
        # Read the entire image
        ir_img = src.read(1)
        if len(ir_img.shape) == 2:
            ir_img = np.expand_dims(ir_img, axis=-1)
            
        # Update metadata for output (3 bands for RGB)
        meta.update(count=3, dtype=rasterio.uint8)
        
        # We need to pad the image if it doesn't divide evenly by stride
        # so that the last tiles cover the edges correctly.
        pad_h = (stride - (height - tile_size) % stride) % stride if height > tile_size else tile_size - height
        pad_w = (stride - (width - tile_size) % stride) % stride if width > tile_size else tile_size - width
        
        # Handle cases where image is smaller than tile_size
        pad_h = max(pad_h, tile_size - height)
        pad_w = max(pad_w, tile_size - width)
        
        padded_ir = np.pad(ir_img, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        padded_height, padded_width, _ = padded_ir.shape
        
        # Accumulators
        output_rgb = np.zeros((padded_height, padded_width, 3), dtype=np.float32)
        weight_sum = np.zeros((padded_height, padded_width, 1), dtype=np.float32)
        
        # Tiling loop
        y_starts = list(range(0, padded_height - tile_size + 1, stride))
        x_starts = list(range(0, padded_width - tile_size + 1, stride))
        
        total_tiles = len(y_starts) * len(x_starts)
        print(f"Processing {total_tiles} tiles...")
        
        tile_count = 0
        with torch.no_grad():
            for y in y_starts:
                for x in x_starts:
                    tile_count += 1
                    
                    # Extract tile
                    tile = padded_ir[y:y+tile_size, x:x+tile_size, :]
                    
                    # Preprocess tile
                    tile_tensor = torch.from_numpy(tile.transpose(2, 0, 1)).float() / 255.0
                    tile_tensor = (tile_tensor - 0.5) / 0.5
                    tile_tensor = tile_tensor.unsqueeze(0).to(device)
                    
                    # Inference
                    fake_rgb = netG(tile_tensor)
                    
                    # Denormalize
                    fake_rgb = (fake_rgb.squeeze(0).cpu().numpy() + 1.0) / 2.0
                    fake_rgb = np.clip(fake_rgb * 255.0, 0, 255).astype(np.float32)
                    fake_rgb = np.transpose(fake_rgb, (1, 2, 0)) # (H, W, 3)
                    
                    # Accumulate with cosine blending
                    output_rgb[y:y+tile_size, x:x+tile_size, :] += fake_rgb * window_2d
                    weight_sum[y:y+tile_size, x:x+tile_size, :] += window_2d
                    
                    if tile_count % 10 == 0 or tile_count == total_tiles:
                        print(f"[{tile_count}/{total_tiles}] Tiles processed")
                        
        # Normalize by weight sum
        weight_sum[weight_sum == 0] = 1.0 # avoid division by zero
        final_rgb = output_rgb / weight_sum
        
        # Crop back to original size
        final_rgb = final_rgb[:height, :width, :]
        final_rgb = np.clip(final_rgb, 0, 255).astype(np.uint8)
        
        # Write output
        with rasterio.open(args.output, 'w', **meta) as dst:
            # rasterio expects (C, H, W)
            dst.write(np.transpose(final_rgb, (2, 0, 1)))
            
    print(f"Successfully saved tiled inference to {args.output}")

if __name__ == '__main__':
    main()
