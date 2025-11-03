"""
Data loading utilities for BigEarthNet v2.0 with DINOv3 feature extraction.

Uses metadata split column to ensure proper train/val/test separation
following the approach from reben-training-scripts.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModel
import rasterio
from tqdm import tqdm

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

# Reverse mapping for predictions
LABEL_TO_NAME = {v: k for k, v in BIGEARTHNET_LABELS.items()}


def load_bigearthnet_rgb(patch_dir):
    """
    Load RGB (B04, B03, B02) bands from a BigEarthNet patch folder.
    Example path:
    BigEarthNet-S2/S2B_MSIL2A_20170831T095029_N9999_R079_T33UXP/S2B_MSIL2A_20170831T095029_N9999_R079_T33UXP_00_00/
    """
    # Sentinel-2 RGB bands
    band_names = ['B04', 'B03', 'B02']
    
    rgb_bands = []
    for band in band_names:
        band_path = os.path.join(patch_dir, f"{os.path.basename(patch_dir)}_{band}.tif")
        with rasterio.open(band_path) as src:
            data = src.read(1).astype(np.float32)
            rgb_bands.append(data)
    
    # Stack to (H, W, 3)
    img_rgb = np.stack(rgb_bands, axis=-1)

    # Normalize reflectance (0–10000 → 0–1 range)
    img_rgb = np.clip(img_rgb / 10000.0, 0, 1)
    
    return img_rgb


class BigEarthNetMetadataLoader:
    """
    Class to handle loading BigEarthNet v2 metadata from parquet files.
    """
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.metadata_file = os.path.join(data_dir, "metadata.parquet")
        self.metadata_snow_cloud_file = os.path.join(data_dir, "metadata_for_patches_with_snow_cloud_or_shadow.parquet")
        self.metadata_df = None
        self.metadata_snow_cloud_df = None
        
    def load_metadata(self):
        """Load the metadata parquet files."""
        if os.path.exists(self.metadata_file):
            self.metadata_df = pd.read_parquet(self.metadata_file)
            print(f"Loaded metadata for {len(self.metadata_df)} patches")
        else:
            print(f"Warning: {self.metadata_file} not found")
            self.metadata_df = None
        
        if os.path.exists(self.metadata_snow_cloud_file):
            self.metadata_snow_cloud_df = pd.read_parquet(self.metadata_snow_cloud_file)
            print(f"Loaded metadata for {len(self.metadata_snow_cloud_df)} patches with snow/cloud/shadow")
        else:
            print(f"Warning: {self.metadata_snow_cloud_file} not found (this is optional)")
            self.metadata_snow_cloud_df = None
    
    def get_labels_for_patch(self, patch_id):
        """Get labels for a specific patch ID."""
        if self.metadata_df is None:
            self.load_metadata()
        
        # Check if metadata was loaded
        if self.metadata_df is None and self.metadata_snow_cloud_df is None:
            return None
        
        # Try exact match first
        def try_find_patch(df, search_id):
            """Try to find patch in dataframe with various ID formats."""
            if df is None:
                return None
            
            col_name = 'patch_id'
            
            # Try exact match
            patch_row = df[df[col_name] == search_id]
            if not patch_row.empty:
                return patch_row.iloc[0]
            
            # Try matching with stripped/cleaned version
            df_cleaned = df[col_name].astype(str).str.strip()
            matches = df_cleaned == search_id.strip()
            if matches.any():
                return df[matches].iloc[0]
            
            # Try partial match (in case the patch_id is a prefix)
            matches = df[col_name].astype(str).str.startswith(search_id)
            if matches.sum() == 1:  # Only if unique match
                return df[matches].iloc[0]
            
            return None
        
        # Search in main metadata
        patch_row = try_find_patch(self.metadata_df, patch_id)
        if patch_row is not None:
            labels = self._extract_labels_from_row(patch_row)
            if labels is not None:
                return labels
        
        # Search in snow/cloud/shadow metadata
        patch_row = try_find_patch(self.metadata_snow_cloud_df, patch_id)
        if patch_row is not None:
            labels = self._extract_labels_from_row(patch_row)
            if labels is not None:
                return labels
        
        return None
    
    def _extract_labels_from_row(self, row):
        """Extract labels from a metadata row."""
        label_vector = np.zeros(len(BIGEARTHNET_LABELS), dtype=np.float32)
        
        # Extract labels from the 'labels' column
        if 'labels' not in row:
            return None
        
        labels = row['labels']
        
        # Check if labels is None or NaN
        if labels is None:
            return None
        if isinstance(labels, float) and pd.isna(labels):
            return None
        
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
            return None
        
        # Match labels to BIGEARTHNET_LABELS
        matched_count = 0
        for label in label_list:
            if isinstance(label, str):
                label = label.strip()
            else:
                label = str(label).strip()
            
            if label in BIGEARTHNET_LABELS:
                label_vector[BIGEARTHNET_LABELS[label]] = 1.0
                matched_count += 1
        
        # Return None if no labels matched
        if matched_count == 0:
            return None
        
        return label_vector


def build_patch_id_to_path_mapping(patch_ids, dataset_base_dir):
    """
    Build a mapping from patch_id to filesystem path for specific patch IDs.
    Skips path validation for speed - assumes all paths exist.
    
    Args:
        patch_ids: List of patch IDs to find paths for
        dataset_base_dir: Base directory containing BigEarthNet-S2 structure
    
    Returns:
        dict: Mapping of patch_id -> path (no validation performed)
    """
    print(f"Constructing paths for {len(patch_ids)} patch IDs...")
    patch_id_to_path = {}
    
    # Parse patch directory structure from patch ID
    # Format: S2A_MSIL2A_20170613T101031_N9999_R022_T32UME_67_25
    # Directory structure: BigEarthNet-S2/S2A_MSIL2A_20170613T101031_N9999_R022_T32UME/S2A_MSIL2A_20170613T101031_N9999_R022_T32UME_67_25/
    
    for patch_id in tqdm(patch_ids, desc="Building patch mapping", unit="patch"):
        # Extract tile name (first 6 parts of patch ID)
        parts = patch_id.split('_')
        if len(parts) < 7:
            continue
        
        tile_name = '_'.join(parts[:6])
        
        # Construct expected path (no validation - will fail at load time if missing)
        patch_path = os.path.join(dataset_base_dir, "BigEarthNet-S2", tile_name, patch_id)
        patch_id_to_path[patch_id] = patch_path
    
    print(f"Constructed paths for {len(patch_id_to_path)} patches")
    return patch_id_to_path


class BigEarthNetDataset(Dataset):
    """
    Dataset class for BigEarthNet v2 with DINOv3 feature extraction.
    Uses metadata split column to ensure proper train/val/test separation.
    """
    def __init__(self, data_dir, processor, model, split='train', 
                 subset_size=None, random_seed=42, patch_id_to_path=None):
        """
        Args:
            data_dir: Base directory containing metadata
            processor: Image processor for DINOv3
            model: DINOv3 model for feature extraction (will be moved to CPU for worker safety)
            split: 'train', 'validation', or 'test' (uses metadata split column)
            subset_size: Number of patches to use (None for all available in split)
            random_seed: Random seed for subset sampling
            patch_id_to_path: Optional pre-computed mapping (if None, will build from metadata)
        """
        self.data_dir = data_dir
        self.processor = processor
        # Move model to CPU to avoid CUDA multiprocessing issues in DataLoader workers
        # Features will be extracted on CPU, then moved to GPU in training loop
        self.model = model.cpu()
        self.model.eval()
        self.split = split
        
        # Initialize metadata loader
        self.metadata_loader = BigEarthNetMetadataLoader(data_dir)
        self.metadata_loader.load_metadata()
        
        if self.metadata_loader.metadata_df is None:
            raise ValueError(f"Could not load metadata from {data_dir}")
        
        # Filter by split column (like reben-training-scripts)
        if 'split' not in self.metadata_loader.metadata_df.columns:
            raise ValueError("Metadata does not contain 'split' column. Cannot use metadata-based splitting.")
        
        split_df = self.metadata_loader.metadata_df[
            self.metadata_loader.metadata_df['split'] == split
        ].reset_index(drop=True)
        
        print(f"Found {len(split_df)} patches in metadata with split='{split}'")
        
        # Get patch IDs with valid labels
        valid_patch_ids = []
        for idx, row in tqdm(split_df.iterrows(), desc=f"Checking labels for {split}", total=len(split_df)):
            patch_id = row['patch_id']
            labels = self.metadata_loader._extract_labels_from_row(row)
            if labels is not None and labels.sum() > 0:
                valid_patch_ids.append(patch_id)
        
        print(f"Found {len(valid_patch_ids)} patches with valid labels in {split} split")
        
        # Sample subset if requested
        original_count = len(valid_patch_ids)
        if subset_size is not None and subset_size < len(valid_patch_ids):
            np.random.seed(random_seed)
            valid_patch_ids = np.random.choice(valid_patch_ids, size=subset_size, replace=False).tolist()
            print(f"Sampled {len(valid_patch_ids)} patches from {original_count} available")
        
        # Build path mapping
        if patch_id_to_path is None:
            self.patch_id_to_path = build_patch_id_to_path_mapping(valid_patch_ids, data_dir)
        else:
            # Use provided mapping, filter to only include patches in our split
            self.patch_id_to_path = {pid: patch_id_to_path[pid] 
                                    for pid in valid_patch_ids 
                                    if pid in patch_id_to_path}
        
        self.patch_ids = list(self.patch_id_to_path.keys())
        self.patch_dirs = list(self.patch_id_to_path.values())
        
        print(f"Final {split} dataset: {len(self.patch_ids)} patches")
    
    def __len__(self):
        return len(self.patch_ids)
    
    def __getitem__(self, idx):
        patch_id = self.patch_ids[idx]
        patch_dir = self.patch_dirs[idx]
        
        # Load image
        img = load_bigearthnet_rgb(patch_dir)
        
        # Load labels using metadata loader
        labels = self.metadata_loader.get_labels_for_patch(patch_id)
        
        if labels is None:
            # Return zero vector as fallback
            labels = np.zeros(len(BIGEARTHNET_LABELS), dtype=np.float32)
        
        # Convert to PIL and process
        img_pil = Image.fromarray((img * 255).astype(np.uint8))
        inputs = self.processor(images=img_pil, return_tensors="pt")
        
        # Extract DINOv3 features on CPU (model is on CPU to avoid CUDA multiprocessing issues)
        # Features will be moved to GPU in the training loop
        with torch.no_grad():
            outputs = self.model(**inputs)
            features = outputs.last_hidden_state[:, 0, :]  # CLS token
        
        return features.squeeze(0), torch.tensor(labels, dtype=torch.float32)


def create_dataloaders(data_dir, processor, model, 
                       train_subset_size=None, val_subset_size=None, test_subset_size=None,
                       batch_size=8, num_workers=4, random_seed=42):
    """
    Create train, validation, and test dataloaders using metadata split column.
    
    Args:
        data_dir: Base directory containing metadata
        processor: DINOv3 image processor
        model: DINOv3 model
        train_subset_size: Number of training samples (None for all)
        val_subset_size: Number of validation samples (None for all)
        test_subset_size: Number of test samples (None for all)
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for dataloaders
        random_seed: Random seed for subset sampling
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    print("="*60)
    print("Creating Datasets and DataLoaders")
    print("="*60)
    
    # Create datasets using metadata split column
    train_dataset = BigEarthNetDataset(
        data_dir, processor, model,
        split='train',
        subset_size=train_subset_size,
        random_seed=random_seed
    )
    
    val_dataset = BigEarthNetDataset(
        data_dir, processor, model,
        split='validation',
        subset_size=val_subset_size,
        random_seed=random_seed
    )
    
    test_dataset = BigEarthNetDataset(
        data_dir, processor, model,
        split='test',
        subset_size=test_subset_size,
        random_seed=random_seed
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\nDataLoader summary:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader

