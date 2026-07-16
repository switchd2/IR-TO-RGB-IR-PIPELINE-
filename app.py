import streamlit as st
import os
import json
import torch
import numpy as np
from PIL import Image
import pandas as pd
from models import Generator
import io

st.set_page_config(page_title="IR to RGB Colorization", layout="wide")

@st.cache_resource
def load_model(checkpoint_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    netG = Generator().to(device)
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        # If it's a full checkpoint (has 'model_state_dict'), extract it. Otherwise assume it's just state_dict.
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
            
        netG.load_state_dict(state_dict)
        netG.eval()
        return netG, device
    return None, device

def colorize_image(model, device, image_bytes):
    # Load and resize
    img_pil = Image.open(io.BytesIO(image_bytes)).convert('L')
    img_pil = img_pil.resize((256, 256), Image.BILINEAR)
    ir_img = np.array(img_pil)
    
    # Normalize to [-1, 1]
    ir_tensor = torch.from_numpy(ir_img).float() / 255.0
    ir_tensor = (ir_tensor - 0.5) / 0.5
    ir_tensor = ir_tensor.unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        fake_rgb = model(ir_tensor)
        
    # Denormalize
    fake_rgb = (fake_rgb.squeeze(0).cpu().numpy() + 1.0) / 2.0
    fake_rgb = np.clip(fake_rgb * 255.0, 0, 255).astype(np.uint8)
    fake_rgb = np.transpose(fake_rgb, (1, 2, 0))
    
    return img_pil, Image.fromarray(fake_rgb)

def main():
    st.title("🛰️ IR to RGB Satellite Image Colorization")
    
    menu = ["Inference", "Training Curves", "Sample Gallery"]
    choice = st.sidebar.selectbox("Navigation", menu)
    
    if choice == "Inference":
        st.header("Colorize Infrared Image")
        
        # Checkpoint selection
        ckpt_dir = 'checkpoints'
        if os.path.exists(ckpt_dir):
            checkpoints = [f for f in os.listdir(ckpt_dir) if f.endswith(('.pth', '.ckpt'))]
        else:
            checkpoints = []
            
        if not checkpoints:
            st.warning("No model checkpoints found. Please train the model first.")
            st.stop()
            
        selected_ckpt = st.selectbox("Select Model Checkpoint", checkpoints)
        selected_ckpt_path = os.path.join(ckpt_dir, selected_ckpt)
        
        uploaded_file = st.file_uploader("Upload IR Image (PNG/JPG/TIF)", type=["png", "jpg", "jpeg", "tif", "tiff"])
        
        if uploaded_file is not None:
            model, device = load_model(selected_ckpt_path)
            
            if model is None:
                st.error("Failed to load model.")
            else:
                if st.button("Colorize"):
                    with st.spinner("Processing..."):
                        img_bytes = uploaded_file.read()
                        orig_pil, colorized_pil = colorize_image(model, device, img_bytes)
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.image(orig_pil, caption="Input IR (Resized to 256x256)", use_column_width=True)
                        with col2:
                            st.image(colorized_pil, caption="Colorized RGB", use_column_width=True)
                            
                        # Download button
                        buf = io.BytesIO()
                        colorized_pil.save(buf, format="PNG")
                        btn = st.download_button(
                            label="Download Result",
                            data=buf.getvalue(),
                            file_name="colorized_result.png",
                            mime="image/png"
                        )
                        
    elif choice == "Training Curves":
        st.header("Training Loss History")
        
        log_file = os.path.join('logs', 'loss_history.json')
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                history = json.load(f)
                
            df = pd.DataFrame(history)
            
            st.subheader("Generator vs Discriminator Loss")
            st.line_chart(df[['G_loss', 'D_loss']])
            
            st.subheader("Components of Generator Loss")
            st.line_chart(df[['L1_loss', 'VGG_loss', 'SSIM_loss']])
        else:
            st.info(f"No '{log_file}' found. Run training to generate logs.")
            
    elif choice == "Sample Gallery":
        st.header("Training Samples")
        
        sample_dir = 'samples'
        if os.path.exists(sample_dir):
            images = [f for f in os.listdir(sample_dir) if f.endswith(('.png', '.jpg'))]
            if images:
                cols = st.columns(3)
                for idx, img_name in enumerate(images):
                    img_path = os.path.join(sample_dir, img_name)
                    with cols[idx % 3]:
                        st.image(img_path, caption=img_name, use_column_width=True)
            else:
                st.info("No samples found in the 'samples' directory.")
        else:
            st.info("The 'samples' directory does not exist.")

if __name__ == '__main__':
    main()
