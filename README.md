# IR to RGB Colorization Pipeline

This project trains a Conditional Generative Adversarial Network (cGAN) to colorize Infrared (IR) satellite imagery into natural RGB images. It includes a complete end-to-end data pipeline to download real Landsat 8/9 data from the USGS, process it into training patches, train the model, and serve it via a Streamlit web app.

---

## 🚀 How to Run the Project

### Step 1: Install Dependencies
Install all required Python packages (PyTorch, Rasterio, Albumentations, Streamlit, etc.):
```bash
pip install -r requirements.txt
```

### Step 2: Download & Prepare the Data
The data pipeline automatically fetches real Landsat 8/9 scenes, extracts the bands, masks out clouds/shadows, and chops them into 256x256 training pairs (IR and RGB).

1. Register for a free USGS EarthExplorer account: [https://earthexplorer.usgs.gov/](https://earthexplorer.usgs.gov/)
2. Set your credentials as environment variables:
   - **Windows:**
     ```cmd
     set USGS_USERNAME=your_username
     set USGS_PASSWORD=your_password
     ```
   - **Linux/Mac:**
     ```bash
     export USGS_USERNAME=your_username
     export USGS_PASSWORD=your_password
     ```
3. Run the automated data download pipeline (this stays under a strict 500 MB budget):
   - **Windows:** `download_data.bat`
   - **Linux/Mac:** `./download_data.sh`

### Step 3: Train the Model
Once the data is downloaded and sitting in `data/train/ir/` and `data/train/rgb/`, you can train the GAN. The training script features Mixed Precision (AMP), Exponential Moving Average (EMA), and Auto-Resume.

- **Windows:** `run_pipeline.bat`
- **Linux/Mac:** `./run_pipeline.sh`

*(If training stops or crashes, simply run it again. It will automatically resume from the `checkpoints/last.ckpt` file!)*

### Step 4: Run the Web App
To visualize your model, colorize new IR images, and view training metrics:
```bash
streamlit run app.py
```

---

## 📂 Project Structure & File Glossary

### 🏃‍♂️ Entry Points
- **`download_data.bat` / `.sh`**: Automates the 6-step data download and extraction pipeline.
- **`run_pipeline.bat` / `.sh`**: Starts or resumes the neural network training loop.
- **`app.py`**: The Streamlit web dashboard for user inference and visualizing training curves.

### 🧠 Core Architecture
- **`config.yaml`**: The central brain of the project. Contains all hyperparameters for Landsat downloading (budget, cloud limits, regions) and Model training (learning rates, batch sizes).
- **`models.py`**: Defines the neural network architectures:
  - `Generator`: An improved U-Net with attention gates and residual blocks.
  - `MultiScaleDiscriminator`: Looks at the image at 3 different scales (resolutions) to ensure large-scale coherence and fine texture details.
- **`losses.py`**: Defines how the model learns:
  - `VGGLoss` (Perceptual Loss): Ensures the generated image looks semantically realistic.
  - `SSIMLoss`: Ensures the structural similarity and luminance match the target RGB.
  - WGAN-GP components to keep training stable.
- **`dataset.py`**: A highly robust PyTorch `Dataset` class (`IRRGBDataset`). It loads images using `rasterio`, applies heavy data augmentations via `albumentations` (flips, rotations, color jitter), and feeds tensors to the GPU.
- **`train_cgan_v2.py`**: The main training loop. Orchestrates the dataset, model, losses, and metrics.
- **`metrics.py`**: Calculates PSNR and SSIM on a held-out validation set at the end of every epoch.
- **`utils.py`**: Helper functions for Exponential Moving Average (EMA) smoothing of weights, automatic checkpoint saving/resuming, and reproducible seeding.
- **`tile_inference.py`**: Advanced inference logic that takes massive full-scale satellite imagery and colorizes it using a sliding window with cosine-blended overlapping edges to prevent visible seams.

### 🛰️ Data Pipeline (`scripts/`)
These scripts are called sequentially by `download_data.bat`:
- **`01_download_scenes.py`**: Queries the USGS API and downloads `.tar` bundles of Landsat 8/9 scenes.
- **`02_extract_bands.py`**: Extracts the specific Blue, Green, Red, NIR, and QA_PIXEL bands and scales them to surface reflectance.
- **`03_cloud_mask.py`**: Decodes the QA_PIXEL bitmask to identify clouds, shadows, and snow.
- **`04_extract_patches.py`**: Slides a 256x256 window over the scene, filtering out clouds, and saves the pairs as efficient `uint8` PNGs to save space.
- **`05_filter_patches.py`**: A secondary quality gate that deletes pure-black borders or featureless patches (like plain ocean).
- **`06_verify_dataset.py`**: Counts the final dataset and generates a preview montage (`data/samples_preview.png`) before training begins.

### 📦 Other
- **`requirements.txt`**: List of Python dependencies required to run the project.
- **`archive/`**: Contains deprecated V1 scripts (old training loops and dummy data generators).