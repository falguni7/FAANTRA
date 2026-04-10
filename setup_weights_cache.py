#!/usr/bin/env python3
"""
Setup script to download and cache pretrained model weights locally.

This ensures weights are stored in the repo directory (pretrained_weights/)
and can be easily transferred to machines without internet access.

Usage:
    python setup_weights_cache.py

This will download RegNetY (rny002, rny004, rny006, rny008) pretrained weights
to ./pretrained_weights/ for offline use.
"""

import os
import sys
import timm

# Set both TORCH_HOME and HF_HOME to local directory before any model loading
local_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pretrained_weights')
os.makedirs(local_cache_dir, exist_ok=True)
# Ensure the hub directory exists for HuggingFace Hub downloads
os.makedirs(os.path.join(local_cache_dir, 'hub'), exist_ok=True)
os.environ['TORCH_HOME'] = local_cache_dir
os.environ['HF_HOME'] = local_cache_dir

def download_weights():
    """Download all RegNetY variants used by FAANTRA."""
    models_to_download = [
        'regnety_002',
        'regnety_004',
        'regnety_006',
        'regnety_008',
    ]
    
    print(f"Setting cache directory to: {local_cache_dir}")
    print(f"TORCH_HOME={os.environ['TORCH_HOME']}\n")
    
    for model_name in models_to_download:
        print(f"Downloading {model_name}...")
        try:
            model = timm.create_model(model_name, pretrained=True)
            print(f"  ✓ Successfully downloaded {model_name}")
        except Exception as e:
            print(f"  ✗ Failed to download {model_name}: {e}")
            return False
    
    print(f"\n{'='*60}")
    print(f"All weights cached to: {local_cache_dir}")
    print(f"Cache structure:")
    os.system(f"find {local_cache_dir} -type f | head -20")
    print(f"\nYou can now transfer the entire 'pretrained_weights/' directory")
    print(f"to another machine and set TORCH_HOME to use it.")
    print(f"{'='*60}")
    return True

if __name__ == '__main__':
    success = download_weights()
    sys.exit(0 if success else 1)
