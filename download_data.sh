#!/usr/bin/env bash
set -e

echo "=== Landsat 8/9 Data Pipeline ==="

if [ -z "$USGS_USERNAME" ] || [ -z "$USGS_PASSWORD" ]; then
    echo "ERROR: USGS_USERNAME and USGS_PASSWORD environment variables must be set."
    echo "Register for free at https://earthexplorer.usgs.gov/"
    exit 1
fi

echo "Step 1/6: Downloading scenes..."
python scripts/01_download_scenes.py --config config.yaml

echo "Step 2/6: Extracting bands..."
python scripts/02_extract_bands.py --config config.yaml

echo "Step 3/6: Generating cloud masks..."
python scripts/03_cloud_mask.py --config config.yaml

echo "Step 4/6: Extracting patches..."
python scripts/04_extract_patches.py --config config.yaml

echo "Step 5/6: Filtering bad patches..."
python scripts/05_filter_patches.py --config config.yaml

echo "Step 6/6: Verifying final dataset..."
python scripts/06_verify_dataset.py --config config.yaml

echo "Done! You can now run the training pipeline."
