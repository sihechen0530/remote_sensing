#!/usr/bin/env python3
"""
Preprocess BigEarthNet dataset and save as NPZ files.

This script loads the entire BigEarthNet S1 and S2 dataset and saves it
as compressed NPZ files for faster loading during training.
"""

import os
import numpy as np
import rasterio
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
import time

# BigEarthNet land type labels (19 classes)
BIGEARTHNET_LABELS = {
    'Urban fabric': 0,
    'Industrial or commercial units': 1,
    'Arable land': 2,
    'Permanent crops': 3,
    'Pastures': 4,
    'Complex cultivation patterns': 5,
    'Land principally occupied by agriculture': 6,
    'Broad-leaved forest': 7,
    'Coniferous forest': 8,
    'Mixed forest': 9,
    'Natural grassland and sparsely vegetated areas': 10,
    'Moors, heathland and sclerophyllous vegetation': 11,
    'Transitional woodland, shrub': 12,
    'Beaches, dunes, sands': 13,
    'Bare rock': 14,
    'Sparsely vegetated areas': 15,
    'Burnt areas': 16,
    'Inland waters': 17,
    'Marine waters': 18
}

def extract_labels_from_row(row):
    """Extract labels from a metadata row."""
    label_vector = np.zeros(len(BIGEARTHNET_LABELS), dtype=np.float32)
    
    if 'labels' not in row:
        return label_vector
    
    labels = row['labels']
    
    if labels is None or (isinstance(labels, float) and pd.isna(labels)):
        return label_vector
    
    # Handle different label formats
    label_list = []
    if isinstance(labels, list):
        label_list = labels
    elif isinstance(labels, str):
        try:
            import ast
            label_list = ast.literal_eval(labels)
        except:
            label_list = [l.strip() for l in labels.split(',') if l.strip()]
    elif isinstance(labels, (np.ndarray, pd.Series)):
        label_list = labels.tolist()
    
    if not isinstance(label_list, list) or len(label_list) == 0:
        return label_vector
    
    # Match labels to BIGEARTHNET_LABELS
    for label in label_list:
        if isinstance(label, str):
            label = label.strip()
        else:
            label = str(label).strip()
        
        if label in BIGEARTHNET_LABELS:
            label_vector[BIGEARTHNET_LABELS[label]] = 1.0
    
    return label_vector

def load_s2_bands(patch_dir, patch_id, bands=None):
    """
    Load Sentinel-2 bands from a patch directory.
    
    Args:
        patch_dir: Path to patch directory
        patch_id: Patch ID
        bands: List of band names (default: 10-band or RGB)
    
    Returns:
        np.ndarray: Stacked bands with shape (H, W, C) or None if loading fails
    """
    if bands is None:
        # Default: 10-band Sentinel-2
        bands = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12']
    
    band_data = []
    
    for band in bands:
        band_path = os.path.join(patch_dir, f"{patch_id}_{band}.tif")
        
        if not os.path.exists(band_path):
            return None
        
        try:
            with rasterio.open(band_path) as src:
                data = src.read(1).astype(np.float32)
                # Normalize reflectance (0–10000 → 0–1 range)
                data = np.clip(data / 10000.0, 0, 1)
                band_data.append(data)
        except Exception as e:
            print(f"Error loading band {band} for {patch_id}: {e}")
            return None
    
    # Stack to (H, W, C)
    return np.stack(band_data, axis=-1)

def load_s1_bands(patch_dir, patch_id):
    """
    Load Sentinel-1 bands (VV and VH polarizations) from a patch directory.
    
    Args:
        patch_dir: Path to patch directory
        patch_id: Patch ID
    
    Returns:
        np.ndarray: Stacked bands with shape (H, W, 2) or None if loading fails
    """
    # Sentinel-1 bands: VV and VH
    bands = ['VV', 'VH']
    band_data = []
    
    for band in bands:
        band_path = os.path.join(patch_dir, f"{patch_id}_{band}.tif")
        
        if not os.path.exists(band_path):
            return None
        
        try:
            with rasterio.open(band_path) as src:
                data = src.read(1).astype(np.float32)
                # S1 data is in dB, typically range [-50, 0]
                # Normalize to [0, 1] range
                data = np.clip((data + 50) / 50.0, 0, 1)
                band_data.append(data)
        except Exception as e:
            print(f"Error loading S1 band {band} for {patch_id}: {e}")
            return None
    
    # Stack to (H, W, 2)
    return np.stack(band_data, axis=-1)

def find_patch_path(patch_id, s2_base_dir, s1_base_dir=None):
    """
    Find the filesystem path for a patch ID.
    
    Args:
        patch_id: Patch ID (e.g., S2A_MSIL2A_20170613T101031_N9999_R022_T32UME_67_25)
        s2_base_dir: Base directory for Sentinel-2 data
        s1_base_dir: Base directory for Sentinel-1 data (optional)
    
    Returns:
        tuple: (s2_path, s1_path) or (s2_path, None) if S1 not found
    """
    # Parse patch directory structure
    # Format: S2A_MSIL2A_20170613T101031_N9999_R022_T32UME_67_25
    parts = patch_id.split('_')
    if len(parts) < 7:
        return None, None
    
    tile_name = '_'.join(parts[:6])  # Up to tile identifier
    
    # Find S2 path
    s2_path = os.path.join(s2_base_dir, tile_name, patch_id)
    if not os.path.exists(s2_path):
        return None, None
    
    # Find S1 path (if provided)
    s1_path = None
    if s1_base_dir:
        # S1 patch ID format is similar but starts with S1
        # Convert S2 patch ID to S1 format
        s1_patch_id = patch_id.replace('S2', 'S1', 1) if patch_id.startswith('S2') else patch_id
        s1_tile_name = '_'.join(s1_patch_id.split('_')[:6])
        potential_s1_path = os.path.join(s1_base_dir, s1_tile_name, s1_patch_id)
        
        # Also try without conversion
        potential_s1_path2 = os.path.join(s1_base_dir, tile_name, patch_id)
        
        if os.path.exists(potential_s1_path):
            s1_path = potential_s1_path
        elif os.path.exists(potential_s1_path2):
            s1_path = potential_s1_path2
    
    return s2_path, s1_path

def process_patch(patch_id, row, s2_base_dir, s1_base_dir, output_dir, 
                  save_s1=True, s2_bands=None, save_format='individual'):
    """
    Process a single patch: load S1/S2 data and save as NPZ.
    
    Args:
        patch_id: Patch ID
        row: Metadata row with labels
        s2_base_dir: Base directory for Sentinel-2
        s1_base_dir: Base directory for Sentinel-1
        output_dir: Output directory for NPZ files
        save_s1: Whether to save S1 data
        s2_bands: List of S2 bands to load
        save_format: 'individual' (one file per patch) or 'batch' (batched files)
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Find patch paths
        s2_path, s1_path = find_patch_path(patch_id, s2_base_dir, s1_base_dir)
        
        if s2_path is None:
            return False
        
        # Load S2 bands
        s2_data = load_s2_bands(s2_path, patch_id, bands=s2_bands)
        if s2_data is None:
            return False
        
        # Load S1 bands if requested and available
        s1_data = None
        if save_s1 and s1_path and os.path.exists(s1_path):
            s1_data = load_s1_bands(s1_path, patch_id)
        
        # Extract labels
        labels = extract_labels_from_row(row)
        
        # Save as NPZ
        if save_format == 'individual':
            output_path = os.path.join(output_dir, f"{patch_id}.npz")
            save_data = {
                's2': s2_data.astype(np.float32),
                'labels': labels
            }
            if s1_data is not None:
                save_data['s1'] = s1_data.astype(np.float32)
            
            np.savez_compressed(output_path, **save_data)
        
        return True
    
    except Exception as e:
        print(f"Error processing patch {patch_id}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Preprocess BigEarthNet dataset to NPZ format')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Base directory containing metadata and BigEarthNet-S2/ directories')
    parser.add_argument('--s1_dir', type=str, default=None,
                       help='Base directory for Sentinel-1 data (optional)')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for NPZ files')
    parser.add_argument('--subset_size', type=int, default=None,
                       help='Process only a subset of patches (for testing)')
    parser.add_argument('--s2_bands', type=str, default='10band',
                       choices=['rgb', '10band'],
                       help='S2 bands to load: rgb (3 bands) or 10band (10 bands)')
    parser.add_argument('--save_s1', action='store_true',
                       help='Save Sentinel-1 data (if available)')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='Number of parallel workers (default: cpu_count)')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Save patches in batches (default: individual files)')
    
    args = parser.parse_args()
    
    # Setup
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    s2_base_dir = data_dir / "BigEarthNet-S2"
    s1_base_dir = Path(args.s1_dir) if args.s1_dir else None
    
    if not s2_base_dir.exists():
        print(f"ERROR: BigEarthNet-S2 directory not found at {s2_base_dir}")
        return
    
    # Load metadata
    print("Loading metadata...")
    metadata_file = data_dir / "metadata.parquet"
    if not metadata_file.exists():
        print(f"ERROR: Metadata file not found at {metadata_file}")
        return
    
    df = pd.read_parquet(metadata_file)
    print(f"Loaded metadata for {len(df)} patches")
    
    # Get patch IDs with valid labels
    print("Filtering patches with valid labels...")
    valid_patch_ids = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Checking labels"):
        labels = extract_labels_from_row(row)
        if labels.sum() > 0:
            valid_patch_ids.append((row['patch_id'], row))
    
    print(f"Found {len(valid_patch_ids)} patches with valid labels")
    
    # Subset if requested
    if args.subset_size and args.subset_size < len(valid_patch_ids):
        import random
        random.seed(42)
        valid_patch_ids = random.sample(valid_patch_ids, args.subset_size)
        print(f"Using subset of {len(valid_patch_ids)} patches")
    
    # Determine S2 bands
    if args.s2_bands == 'rgb':
        s2_bands = ['B04', 'B03', 'B02']  # RGB
    else:
        s2_bands = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12']
    
    # Process patches
    print(f"\nProcessing {len(valid_patch_ids)} patches...")
    print(f"S2 bands: {s2_bands}")
    print(f"Save S1: {args.save_s1}")
    print(f"Output directory: {output_dir}")
    
    num_workers = args.num_workers if args.num_workers else min(cpu_count(), 8)
    print(f"Using {num_workers} workers")
    
    successful = 0
    failed = 0
    
    start_time = time.time()
    
    # Process with parallel workers
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        for patch_id, row in valid_patch_ids:
            future = executor.submit(
                process_patch,
                patch_id, row,
                str(s2_base_dir),
                str(s1_base_dir) if s1_base_dir else None,
                str(output_dir),
                args.save_s1,
                s2_bands,
                'individual'
            )
            futures.append((future, patch_id))
        
        # Collect results
        for future, patch_id in tqdm(futures, desc="Processing patches"):
            try:
                success = future.result()
                if success:
                    successful += 1
                else:
                    failed += 1
            except Exception as e:
                print(f"Error processing {patch_id}: {e}")
                failed += 1
    
    elapsed_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print("Processing Complete!")
    print(f"{'='*60}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total: {len(valid_patch_ids)}")
    print(f"Time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    print(f"Output directory: {output_dir}")

if __name__ == "__main__":
    main()

