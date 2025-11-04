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
from torch.utils.data._utils.collate import default_collate
from transformers import AutoImageProcessor, AutoModel
import rasterio
from rasterio.io import MemoryFile
from tqdm import tqdm
import lmdb
import pickle
import json

# Try to import safetensors for BENv2 LMDB format
try:
    from safetensors.numpy import load as safetensors_load
    SAFETENSORS_AVAILABLE = True
except ImportError:
    try:
        from safetensors import numpy as safetensors_numpy
        safetensors_load = safetensors_numpy.load
        SAFETENSORS_AVAILABLE = True
    except ImportError:
        SAFETENSORS_AVAILABLE = False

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


class BigEarthNetLMDBDataset(Dataset):
    """
    Dataset class for BigEarthNet v2 using LMDB.
    
    Supports two LMDB formats:
    1. Pre-extracted DINOv3 features (keys: "split/patch_id")
    2. Raw images (keys: patch_id, requires metadata and processor/model for feature extraction)
    """
    def __init__(self, lmdb_path, split='train', subset_size=None, random_seed=42,
                 data_dir=None, processor=None, model=None):
        """
        Args:
            lmdb_path: Path to LMDB database
            split: 'train', 'validation', or 'test'
            subset_size: Number of patches to use (None for all available in split)
            random_seed: Random seed for subset sampling
            data_dir: Base directory containing metadata (required for raw image LMDB)
            processor: DINOv3 image processor (required for raw image LMDB)
            model: DINOv3 model (required for raw image LMDB, will be moved to CPU)
        """
        self.lmdb_path = lmdb_path
        self.split = split
        self.data_dir = data_dir
        self.processor = processor
        self.model = model
        self.use_raw_images = False
        
        # Open LMDB environment (readonly)
        self.env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        
        # Build list of keys for this split
        # First, try to find keys with split prefix (format: "train/patch_id")
        prefix = f"{split}/".encode('utf-8')
        print(f"Scanning LMDB for {split} split...")
        self.keys = []
        
        with self.env.begin(write=False) as txn:
            cursor = txn.cursor()
            
            # Try prefix-based search first (for pre-extracted features)
            if cursor.set_range(prefix):
                for key, _ in cursor:
                    if key.startswith(prefix):
                        patch_id = key[len(prefix):].decode('utf-8')
                        self.keys.append((key, patch_id))
                    else:
                        break
            
            # If no keys found with prefix, check if keys are just patch IDs (raw images)
            if len(self.keys) == 0:
                print(f"No keys found with '{split}/' prefix. Checking for raw image LMDB...")
                # Sample a few keys to understand the format
                sample_keys = []
                cursor.first()
                for i, (key, _) in enumerate(cursor):
                    if i >= 5:  # Sample first 5 keys
                        break
                    try:
                        sample_keys.append(key.decode('utf-8'))
                    except:
                        sample_keys.append(str(key))
                
                if sample_keys:
                    print(f"Detected raw image LMDB format (keys are patch IDs like '{sample_keys[0]}')")
                    print(f"Using metadata to filter by split and extracting DINOv3 features on-the-fly...")
                    
                    # Load metadata to get patch IDs for this split
                    if data_dir is None:
                        raise ValueError(
                            f"data_dir must be provided when using raw image LMDB. "
                            f"Please provide --data_dir argument."
                        )
                    # Note: processor/model are NOT required here anymore, since we extract features
                    # in the training/evaluation loop in batches on GPU.
                    
                    self.use_raw_images = True
                    metadata_loader = BigEarthNetMetadataLoader(data_dir)
                    metadata_loader.load_metadata()
                    
                    if metadata_loader.metadata_df is None:
                        raise ValueError(f"Could not load metadata from {data_dir}")
                    
                    # Filter by split column
                    split_df = metadata_loader.metadata_df[
                        metadata_loader.metadata_df['split'] == split
                    ].reset_index(drop=True)
                    
                    print(f"Found {len(split_df)} patches in metadata with split='{split}'")
                    
                    # Get patch IDs with valid labels that exist in LMDB
                    for idx, row in tqdm(split_df.iterrows(), desc=f"Checking labels and LMDB keys for {split}", total=len(split_df)):
                        patch_id = row['patch_id']
                        labels = metadata_loader._extract_labels_from_row(row)
                        if labels is not None and labels.sum() > 0:
                            # Check if patch exists in LMDB
                            key = patch_id.encode('utf-8')
                            if txn.get(key) is not None:
                                self.keys.append((key, patch_id))
                                self.labels_dict = getattr(self, 'labels_dict', {})
                                self.labels_dict[patch_id] = labels
                    
                    # Store metadata loader for label access
                    self.metadata_loader = metadata_loader
                    
                    # Don't load model here - features will be extracted in batches on GPU
                    # This avoids loading model in each worker process
                    self.model = None
                    self.processor = None
        
        original_count = len(self.keys)
        if original_count > 0:
            print(f"Found {original_count} samples in LMDB for {split} split")
        else:
            raise ValueError(
                f"No samples found for '{split}' split in LMDB at '{lmdb_path}'. "
                f"Please verify the LMDB contains data for this split."
            )
        
        # Sample subset if requested
        if subset_size is not None and subset_size < len(self.keys):
            np.random.seed(random_seed)
            indices = np.random.choice(len(self.keys), size=subset_size, replace=False)
            self.keys = [self.keys[i] for i in indices]
            print(f"Sampled {len(self.keys)} patches from {original_count} available")
        
        print(f"Final {split} dataset: {len(self.keys)} patches")
    
    def _parse_lmdb_value(self, value_bytes):
        """Parse LMDB value - supports both safetensors format and JSON+binary format."""
        # Try safetensors format first (BENv2.lmdb uses this)
        if SAFETENSORS_AVAILABLE:
            try:
                tensors = safetensors_load(value_bytes)
                # BENv2.lmdb stores bands as separate tensors with band names as keys
                # For Sentinel-2: keys are like "B02", "B03", "B04", etc.
                # For Sentinel-1: keys are "VV", "VH"
                # Return the tensors dict directly - we'll handle RGB extraction in _load_rgb_from_lmdb
                return None, tensors  # No metadata needed for safetensors format
            except Exception:
                pass  # Not safetensors format, try JSON format
        
        # Try JSON + binary format (older format)
        try:
            newline_idx = value_bytes.find(b'\n')
            if newline_idx != -1:
                # Parse JSON metadata
                json_bytes = value_bytes[:newline_idx]
                metadata = json.loads(json_bytes.decode('utf-8'))
                
                # Extract image bytes (we only need image, not reference)
                start_idx = newline_idx + 1
                img_len = metadata['img_len']
                img_bytes = value_bytes[start_idx:start_idx + img_len]
                
                return metadata, img_bytes
        except Exception:
            pass
        
        raise ValueError("Could not parse LMDB value - unknown format. Expected safetensors or JSON+binary format.")
    
    def _load_rgb_from_lmdb(self, img_data):
        """Load RGB bands from image data stored in LMDB.
        
        Args:
            img_data: Either safetensors dict (for BENv2 format) or bytes (for JSON+binary format)
        """
        # Handle safetensors format (BENv2.lmdb)
        if isinstance(img_data, dict):
            # BENv2.lmdb stores bands as separate tensors with band names as keys
            # Sentinel-2: keys are "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"
            # Sentinel-1: keys are "VV", "VH"
            
            if "B04" in img_data and "B03" in img_data and "B02" in img_data:
                # Sentinel-2: Extract RGB bands
                b04 = img_data["B04"]
                b03 = img_data["B03"]
                b02 = img_data["B02"]
                
                # Convert to numpy if needed (safetensors returns numpy arrays)
                if isinstance(b04, torch.Tensor):
                    b04 = b04.cpu().numpy()
                if isinstance(b03, torch.Tensor):
                    b03 = b03.cpu().numpy()
                if isinstance(b02, torch.Tensor):
                    b02 = b02.cpu().numpy()
                
                # Ensure all bands are 2D arrays (H, W)
                # BigEarthNet patches are typically 120x120 pixels
                if len(b04.shape) == 1:
                    # If 1D, reshape assuming square image
                    side_len = int(np.sqrt(len(b04)))
                    if side_len * side_len != len(b04):
                        raise ValueError(f"Cannot reshape 1D band array of length {len(b04)} to square image")
                    b04 = b04.reshape(side_len, side_len)
                    b03 = b03.reshape(side_len, side_len)
                    b02 = b02.reshape(side_len, side_len)
                elif len(b04.shape) == 2:
                    # Already 2D, check if it's the expected shape
                    if b04.shape[0] == 1 or b04.shape[1] == 1:
                        # If one dimension is 1, it might be a flattened array
                        # Try to reshape to square
                        total_pixels = b04.shape[0] * b04.shape[1]
                        side_len = int(np.sqrt(total_pixels))
                        if side_len * side_len == total_pixels:
                            b04 = b04.flatten().reshape(side_len, side_len)
                            b03 = b03.flatten().reshape(side_len, side_len)
                            b02 = b02.flatten().reshape(side_len, side_len)
                elif len(b04.shape) > 2:
                    # If 3D+, squeeze to remove singleton dimensions
                    b04 = b04.squeeze()
                    b03 = b03.squeeze()
                    b02 = b02.squeeze()
                    
                    # If still not 2D after squeezing, try to reshape
                    if len(b04.shape) != 2:
                        # Flatten and reshape to square
                        total_pixels = np.prod(b04.shape)
                        side_len = int(np.sqrt(total_pixels))
                        if side_len * side_len == total_pixels:
                            b04 = b04.flatten().reshape(side_len, side_len)
                            b03 = b03.flatten().reshape(side_len, side_len)
                            b02 = b02.flatten().reshape(side_len, side_len)
                        else:
                            raise ValueError(f"Cannot reshape band with shape {b04.shape} to 2D (H, W)")
                
                # Ensure all bands have the same shape (should be 2D now)
                if len(b04.shape) != 2:
                    raise ValueError(f"Band B04 has unexpected shape after processing: {b04.shape}, expected 2D (H, W)")
                if b04.shape != b03.shape or b04.shape != b02.shape:
                    raise ValueError(f"Band shape mismatch after processing: B04={b04.shape}, B03={b03.shape}, B02={b02.shape}")
                
                # Stack to (H, W, 3)
                rgb_bands = [b04, b03, b02]  # B04 (R), B03 (G), B02 (B)
                img_rgb = np.stack(rgb_bands, axis=-1)
                
                # Validate shape
                if len(img_rgb.shape) != 3 or img_rgb.shape[2] != 3:
                    raise ValueError(
                        f"Invalid RGB image shape after stacking: {img_rgb.shape}, expected (H, W, 3). "
                        f"Band shapes: B04={b04.shape}, B03={b03.shape}, B02={b02.shape}"
                    )
                
                # Normalize reflectance (0–10000 → 0–1 range)
                img_rgb = np.clip(img_rgb / 10000.0, 0, 1)
                return img_rgb
            elif "VV" in img_data and "VH" in img_data:
                # Sentinel-1: VV, VH bands - create pseudo-RGB
                rgb_bands = [img_data["VV"], img_data["VH"], img_data["VV"]]  # VV, VH, VV
                img_rgb = np.stack(rgb_bands, axis=-1)
                # Normalize (Sentinel-1 values might be in dB, but we'll normalize anyway)
                img_rgb = np.clip(img_rgb / 10000.0, 0, 1)
                return img_rgb
            else:
                # Fallback: try to use first available bands
                band_keys = list(img_data.keys())
                if len(band_keys) >= 3:
                    rgb_bands = [img_data[band_keys[0]], img_data[band_keys[1]], img_data[band_keys[2]]]
                elif len(band_keys) == 2:
                    rgb_bands = [img_data[band_keys[0]], img_data[band_keys[1]], img_data[band_keys[0]]]
                else:
                    rgb_bands = [img_data[band_keys[0]], img_data[band_keys[0]], img_data[band_keys[0]]]
                img_rgb = np.stack(rgb_bands, axis=-1)
                img_rgb = np.clip(img_rgb / 10000.0, 0, 1)
                return img_rgb
        
        # Handle binary bytes format (JSON + binary, old format)
        elif isinstance(img_data, bytes):
            # Load image using rasterio
            with MemoryFile(img_data) as mem:
                with mem.open() as src:
                    # BENv2 LMDB stores Sentinel-2 with 10 bands in order:
                    # B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12
                    # So indices are: B02=0, B03=1, B04=2
                    # For RGB display, we want: B04 (Red), B03 (Green), B02 (Blue)
                    bands = src.read()  # Shape: (num_bands, height, width)
                    
                    num_bands = bands.shape[0]
                    
                    if num_bands >= 3:
                        # Sentinel-2: Extract B04, B03, B02 (indices 2, 1, 0)
                        # Order for RGB: [B04, B03, B02] = [bands[2], bands[1], bands[0]]
                        # bands[i] has shape (height, width)
                        rgb_bands = [bands[2], bands[1], bands[0]]  # B04 (R), B03 (G), B02 (B)
                    elif num_bands == 2:
                        # Sentinel-1: VV, VH bands - create pseudo-RGB by duplicating bands
                        # Use VV as all channels or create a composite
                        rgb_bands = [bands[0], bands[1], bands[0]]  # VV, VH, VV
                    else:
                        # Fallback: repeat first band
                        rgb_bands = [bands[0], bands[0], bands[0]]
                    
                    # Stack to (H, W, 3)
                    img_rgb = np.stack(rgb_bands, axis=-1)
                    
                    # Normalize reflectance (0–10000 → 0–1 range) for Sentinel-2
                    # For Sentinel-1 (dB values), clipping might be different, but we'll normalize anyway
                    img_rgb = np.clip(img_rgb / 10000.0, 0, 1)
                    
                    return img_rgb
        else:
            raise ValueError(f"Unexpected image data type: {type(img_data)}")
    
    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, idx):
        key, patch_id = self.keys[idx]
        
        if self.use_raw_images:
            # Load raw image from LMDB and extract features
            with self.env.begin(write=False) as txn:
                value_bytes = txn.get(key)
                if value_bytes is None:
                    raise ValueError(f"Key not found in LMDB: {key}")
                
                metadata, img_data = self._parse_lmdb_value(value_bytes)
                img_rgb = self._load_rgb_from_lmdb(img_data)
            
            # Get labels from metadata
            labels = self.labels_dict.get(patch_id)
            if labels is None:
                labels = self.metadata_loader.get_labels_for_patch(patch_id)
                if labels is None:
                    labels = np.zeros(len(BIGEARTHNET_LABELS), dtype=np.float32)
            
            # Return raw image instead of extracting features here
            # Features will be extracted in batches on GPU in training loop (much faster)
            # Return as numpy array (H, W, 3) - will be converted to PIL in training loop
            # This is more efficient than converting to PIL here
            
            # Validate image shape before returning
            if len(img_rgb.shape) != 3 or img_rgb.shape[2] != 3:
                raise ValueError(
                    f"Invalid image shape returned from _load_rgb_from_lmdb: {img_rgb.shape}, "
                    f"expected (H, W, 3). Patch ID: {patch_id}"
                )
            
            return img_rgb, torch.tensor(labels, dtype=torch.float32)
        else:
            # Load pre-extracted features from LMDB
            with self.env.begin(write=False) as txn:
                value_bytes = txn.get(key)
                if value_bytes is None:
                    raise ValueError(f"Key not found in LMDB: {key}")
                
                data = pickle.loads(value_bytes)
                features = torch.tensor(data['features'], dtype=torch.float32)
                labels = torch.tensor(data['labels'], dtype=torch.float32)
            
            return features, labels
    
    def __del__(self):
        """Close LMDB environment when dataset is deleted."""
        if hasattr(self, 'env'):
            self.env.close()


def create_dataloaders(data_dir, processor, model, 
                       train_subset_size=None, val_subset_size=None, test_subset_size=None,
                       batch_size=8, num_workers=4, random_seed=42,
                       lmdb_path=None, splits=("train", "validation", "test")):
    """
    Create train, validation, and test dataloaders.
    
    Supports two modes:
    1. Standard mode: Loads images and extracts features on-the-fly
    2. LMDB mode: Loads pre-extracted features from LMDB (faster)
    
    Args:
        data_dir: Base directory containing metadata (required for standard mode)
        processor: DINOv3 image processor (required for standard mode, ignored in LMDB mode)
        model: DINOv3 model (required for standard mode, ignored in LMDB mode)
        train_subset_size: Number of training samples (None for all)
        val_subset_size: Number of validation samples (None for all)
        test_subset_size: Number of test samples (None for all)
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for dataloaders
        random_seed: Random seed for subset sampling
        lmdb_path: Path to LMDB database (if provided, uses LMDB mode)
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    print("="*60)
    print("Creating Datasets and DataLoaders")
    print("="*60)
    
    if lmdb_path is not None:
        # LMDB mode: Use LMDB (either pre-extracted features or raw images)
        print(f"Using LMDB mode: {lmdb_path}")
        train_dataset = (BigEarthNetLMDBDataset(
            lmdb_path,
            split='train',
            subset_size=train_subset_size,
            random_seed=random_seed,
            data_dir=data_dir,
            processor=processor,
            model=model
        ) if 'train' in splits else None)
        
        val_dataset = (BigEarthNetLMDBDataset(
            lmdb_path,
            split='validation',
            subset_size=val_subset_size,
            random_seed=random_seed,
            data_dir=data_dir,
            processor=processor,
            model=model
        ) if 'validation' in splits else None)
        
        test_dataset = (BigEarthNetLMDBDataset(
            lmdb_path,
            split='test',
            subset_size=test_subset_size,
            random_seed=random_seed,
            data_dir=data_dir,
            processor=processor,
            model=model
        ) if 'test' in splits else None)
    else:
        # Standard mode: Extract features on-the-fly
        print("Using standard mode: extracting features on-the-fly")
        train_dataset = (BigEarthNetDataset(
            data_dir, processor, model,
            split='train',
            subset_size=train_subset_size,
            random_seed=random_seed
        ) if 'train' in splits else None)
        
        val_dataset = (BigEarthNetDataset(
            data_dir, processor, model,
            split='validation',
            subset_size=val_subset_size,
            random_seed=random_seed
        ) if 'validation' in splits else None)
        
        test_dataset = (BigEarthNetDataset(
            data_dir, processor, model,
            split='test',
            subset_size=test_subset_size,
            random_seed=random_seed
        ) if 'test' in splits else None)
    
    # Custom collate function for raw images (numpy arrays)
    def collate_fn(batch):
        """Custom collate function that handles numpy arrays properly."""
        images, labels = zip(*batch)
        
        # Check if images are numpy arrays (raw images)
        if isinstance(images[0], np.ndarray):
            # Return as list of numpy arrays (will be processed in training loop)
            labels = torch.stack([torch.as_tensor(l) for l in labels])
            return list(images), labels
        else:
            # Use default collate for tensors (pre-extracted features)
            return default_collate(batch)
    
    # Determine if we need custom collate (check if dataset returns raw images)
    use_custom_collate = False
    if lmdb_path is not None:
        # Check any available dataset sample to decide
        probe_dataset = None
        for ds in (train_dataset, val_dataset, test_dataset):
            if ds is not None:
                probe_dataset = ds
                break
        if probe_dataset is not None and len(probe_dataset) > 0:
            sample_img, _ = probe_dataset[0]
            if isinstance(sample_img, np.ndarray):
                use_custom_collate = True
    
    # Create dataloaders
    collate_fn_to_use = collate_fn if use_custom_collate else default_collate
    
    train_loader = (DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn_to_use
    ) if train_dataset is not None else None)
    
    val_loader = (DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn_to_use
    ) if val_dataset is not None else None)
    
    test_loader = (DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn_to_use
    ) if test_dataset is not None else None)
    
    print(f"\nDataLoader summary:")
    if train_loader is not None:
        print(f"  Train batches: {len(train_loader)}")
    if val_loader is not None:
        print(f"  Val batches: {len(val_loader)}")
    if test_loader is not None:
        print(f"  Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader

