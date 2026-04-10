#!/usr/bin/env python3
"""
Utility functions for managing pretrained model weights cache.

Provides functions to:
- Check cache status
- Download weights to local directory
- Transfer weights between machines
- Clear cache if needed
"""

import os
import shutil
from pathlib import Path

def get_cache_dir():
    """Get the local pretrained weights cache directory."""
    repo_root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(repo_root, 'pretrained_weights')

def get_cache_status():
    """Print detailed cache status and storage information."""
    cache_dir = get_cache_dir()
    
    print(f"\n{'='*70}")
    print(f"PRETRAINED WEIGHTS CACHE STATUS")
    print(f"{'='*70}")
    print(f"Location: {cache_dir}")
    
    if not os.path.exists(cache_dir):
        print("Status: Cache directory does not exist yet")
        print("\nTo download weights, run:")
        print("  python setup_weights_cache.py")
        return False
    
    # Count files and calculate size
    total_size = 0
    file_count = 0
    for root, dirs, files in os.walk(cache_dir):
        for file in files:
            file_path = os.path.join(root, file)
            total_size += os.path.getsize(file_path)
            file_count += 1
    
    if file_count == 0:
        print("Status: Cache directory exists but is empty")
        print("\nTo download weights, run:")
        print("  python setup_weights_cache.py")
    else:
        size_mb = total_size / (1024 * 1024)
        print(f"Status: ✓ Cached ({file_count} files, {size_mb:.2f} MB)")
        print(f"\nCache contents:")
        for item in sorted(os.listdir(cache_dir)):
            item_path = os.path.join(cache_dir, item)
            if os.path.isdir(item_path):
                print(f"  📁 {item}/")
                # List subdirectories
                try:
                    for subitem in os.listdir(item_path):
                        subpath = os.path.join(item_path, subitem)
                        if os.path.isdir(subpath):
                            print(f"      📁 {subitem}/")
                except:
                    pass
    
    print(f"\n{'='*70}")
    print(f"TRANSFER INSTRUCTIONS:")
    print(f"{'='*70}")
    print(f"To transfer cache to another machine:")
    print(f"  1. Tar the cache directory:")
    print(f"     tar -czf pretrained_weights.tar.gz pretrained_weights/")
    print(f"  2. Transfer to remote machine")
    print(f"  3. Extract in the FAANTRA repo root:")
    print(f"     tar -xzf pretrained_weights.tar.gz")
    print(f"  4. Weights will automatically be loaded from local cache")
    print(f"     (TORCH_HOME and HF_HOME set automatically in main.py/test.py)")
    print(f"\nWeights will automatically be used from the local cache.")
    print(f"{'='*70}\n")
    
    return file_count > 0

def prepare_transfer(output_file='pretrained_weights.tar.gz'):
    """Create a compressed archive of the cache for transfer."""
    cache_dir = get_cache_dir()
    repo_root = os.path.dirname(os.path.abspath(__file__))
    
    if not os.path.exists(cache_dir) or not os.listdir(cache_dir):
        print(f"Error: Cache directory is empty. Run 'python setup_weights_cache.py' first.")
        return False
    
    output_path = os.path.join(repo_root, output_file)
    print(f"Creating archive: {output_path}")
    
    try:
        shutil.make_archive(
            output_path.replace('.tar.gz', ''),
            'gztar',
            repo_root,
            'pretrained_weights'
        )
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✓ Archive created: {output_path} ({size_mb:.2f} MB)")
        print(f"\nTransfer command:")
        print(f"  scp {output_path} user@remote:/path/to/FAANTRA/")
        return True
    except Exception as e:
        print(f"✗ Error creating archive: {e}")
        return False

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'create-archive':
            prepare_transfer()
        else:
            print(f"Unknown command: {sys.argv[1]}")
    else:
        get_cache_status()
