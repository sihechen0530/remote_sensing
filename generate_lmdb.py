#!/usr/bin/env python3
import os
import sys
import tarfile
import subprocess
import lmdb
import rasterio
import numpy as np
import json
import logging
from datetime import datetime
import glob
from tqdm import tqdm
from collections import defaultdict

try:
    from safetensors.numpy import save as safetensors_save
except ImportError:
    try:
        from safetensors import numpy as safetensors_numpy
        safetensors_save = safetensors_numpy.save
    except ImportError:
        raise ImportError("safetensors library is required. Install with: pip install safetensors")

# ------------------------------
# CONFIGURATION
# ------------------------------
DIR = "remote_sensing_mock"
S1_DIR = f"/projects/SuperResolutionData/sihe.chen/{DIR}/BigEarthNet-S1"          # Sentinel-1 images
S2_DIR = f"/projects/SuperResolutionData/sihe.chen/{DIR}/BigEarthNet-S2"          # Sentinel-2 images
REFERENCE_TARZST = f"/projects/SuperResolutionData/sihe.chen/{DIR}/Reference_Maps.tar.zst"
LMDB_PATH = f"/projects/SuperResolutionData/sihe.chen/{DIR}/BENv2.lmdb"        # Output LMDB
INDEX_MAP_PATH = f"/projects/SuperResolutionData/sihe.chen/{DIR}/BENv2_index.json"  # Index map cache
MAP_SIZE = 200 * 1024**3        # Adjust as needed for DB size (~200 GB)
BATCH_SIZE = 500                 # Commit every N entries

# Test/Subset mode configuration
TEST_MODE = False                 # Set to True to process only a subset for testing
MAX_TILES = 100                  # Maximum number of tiles to process in test mode (None = all)
MAX_INDEX_FILES = 1000           # Maximum files to index when in test mode (None = all)

# ------------------------------
# LOGGING SETUP
# ------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ------------------------------
# HELPER FUNCTIONS
# ------------------------------

def extract_patch_prefix_and_band(filename):
    """
    Extract patch prefix and band name from filename.
    
    Examples:
        'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_75_43_B01.tif' -> 
            ('S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_75_43', 'B01')
        'S1A_IW_GRDH_1SDV_20170613T165043_33UUP_70_48_VV.tif' -> 
            ('S1A_IW_GRDH_1SDV_20170613T165043_33UUP_70_48', 'VV')
    """
    basename = os.path.splitext(filename)[0]
    # Find the last underscore and split there
    # Format: <prefix>_<band>
    # Band names are typically 2-3 characters (B01, B12, VV, VH, B8A)
    parts = basename.rsplit('_', 1)
    if len(parts) == 2:
        patch_prefix = parts[0]
        band_name = parts[1]
        # Validate band name format (should be alphanumeric, 2-4 chars)
        if band_name and len(band_name) >= 2 and len(band_name) <= 4:
            return patch_prefix, band_name
    # Fallback: if no underscore pattern, return whole name
    logger.debug(f"Could not extract band from filename: {filename}")
    return basename, None

def read_band_file(file_path):
    """Read a band file and return numpy array"""
    logger.debug(f"Reading band file: {file_path}")
    with rasterio.open(file_path) as src:
        # Read first band (assuming single-band files)
        arr = src.read(1)
    logger.debug(f"Read array shape: {arr.shape}, dtype: {arr.dtype}")
    return arr

def read_reference_map(file_bytes):
    """Read reference map from bytes and return numpy array"""
    from rasterio.io import MemoryFile
    logger.debug(f"Reading reference map: {len(file_bytes)} bytes")
    with MemoryFile(file_bytes) as mem:
        with mem.open() as src:
            # Read first band (reference maps are single-band)
            arr = src.read(1)
    logger.debug(f"Read reference array shape: {arr.shape}, dtype: {arr.dtype}")
    return arr

def create_safetensors_bytes(data_dict):
    """Convert dictionary of numpy arrays to safetensors bytes"""
    # Ensure arrays are contiguous and in the right shape
    tensors = {}
    for key, arr in data_dict.items():
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"Expected numpy array for key '{key}', got {type(arr)}")
        # Ensure array is contiguous
        if not arr.flags['C_CONTIGUOUS']:
            arr = np.ascontiguousarray(arr)
        tensors[key] = arr
    
    # Save to bytes
    return safetensors_save(tensors)

def save_index_map(patch_index, index_path):
    """Save the patch index map to a JSON file"""
    logger.info(f"Saving index map to {index_path}")
    try:
        # Convert defaultdict to regular dict for JSON serialization
        serializable_index = {k: dict(v) for k, v in patch_index.items()}
        with open(index_path, 'w') as f:
            json.dump(serializable_index, f, indent=2)
        logger.info(f"Successfully saved index map with {len(patch_index)} patches")
    except Exception as e:
        logger.error(f"Failed to save index map: {e}", exc_info=True)
        raise

def load_index_map(index_path):
    """Load the patch index map from a JSON file"""
    logger.info(f"Loading index map from {index_path}")
    try:
        with open(index_path, 'r') as f:
            data = json.load(f)
        # Convert back to defaultdict
        patch_index = defaultdict(dict)
        for patch_id, bands in data.items():
            patch_index[patch_id] = dict(bands)
        logger.info(f"Successfully loaded index map with {len(patch_index)} patches")
        return patch_index
    except FileNotFoundError:
        logger.debug(f"Index map file not found: {index_path}")
        return None
    except Exception as e:
        logger.error(f"Failed to load index map: {e}", exc_info=True)
        return None

# ------------------------------
# BUILD LMDB
# ------------------------------

def build_benv2_lmdb(s1_dir, s2_dir, reference_tar_zst, lmdb_path, index_map_path, 
                     test_mode=False, max_tiles=None, max_index_files=None):
    start_time = datetime.now()
    logger.info("=" * 60)
    logger.info("Starting BENv2 LMDB build process (safetensors format)")
    logger.info("=" * 60)
    
    if test_mode:
        logger.warning("=" * 60)
        logger.warning("TEST MODE ENABLED - Processing subset only!")
        logger.warning("=" * 60)
        # Use test-specific paths
        base_name = os.path.splitext(lmdb_path)[0]
        lmdb_path = f"{base_name}_test.lmdb"
        index_map_path = f"{os.path.splitext(index_map_path)[0]}_test.json"
        logger.info(f"Using test paths:")
        logger.info(f"  LMDB_PATH: {lmdb_path}")
        logger.info(f"  INDEX_MAP_PATH: {index_map_path}")
    
    logger.info(f"Configuration:")
    logger.info(f"  S1_DIR: {s1_dir}")
    logger.info(f"  S2_DIR: {s2_dir}")
    logger.info(f"  REFERENCE_TARZST: {reference_tar_zst}")
    logger.info(f"  LMDB_PATH: {lmdb_path}")
    logger.info(f"  INDEX_MAP_PATH: {index_map_path}")
    logger.info(f"  MAP_SIZE: {MAP_SIZE / (1024**3):.2f} GB")
    logger.info(f"  BATCH_SIZE: {BATCH_SIZE}")
    if test_mode:
        logger.info(f"  TEST_MODE: {test_mode}")
        logger.info(f"  MAX_TILES: {max_tiles}")
        logger.info(f"  MAX_INDEX_FILES: {max_index_files}")
    
    logger.info("Opening LMDB environment...")
    env = lmdb.open(lmdb_path, map_size=MAP_SIZE)
    
    # Check for existing entries in LMDB to enable resume functionality
    processed_patches = set()
    existing_ref_maps = set()
    if os.path.exists(lmdb_path):
        logger.info("Checking for existing entries in LMDB...")
        try:
            with env.begin() as read_txn:
                cursor = read_txn.cursor()
                existing_count = 0
                for key, _ in cursor:
                    existing_count += 1
                    try:
                        key_str = key.decode('utf-8')
                        # Check if it's a reference map (ends with _reference_map)
                        if key_str.endswith('_reference_map'):
                            patch_prefix = key_str[:-len('_reference_map')]
                            existing_ref_maps.add(patch_prefix)
                            # Also mark patch as processed if reference map exists
                            processed_patches.add(patch_prefix)
                        else:
                            # It's a patch entry
                            processed_patches.add(key_str)
                    except Exception as e:
                        logger.debug(f"Could not decode key: {e}")
                        continue
                
                if existing_count > 0:
                    logger.info(f"Found {existing_count} existing entries in LMDB")
                    logger.info(f"  - {len(processed_patches)} patches already processed")
                    logger.info(f"  - {len(existing_ref_maps)} reference maps already processed")
                    logger.info("Will skip already processed patches/reference maps (resume mode)")
                else:
                    logger.info("LMDB exists but is empty, starting fresh")
        except Exception as e:
            logger.warning(f"Could not read existing LMDB entries: {e}. Will process all patches.")
            processed_patches = set()
            existing_ref_maps = set()
    else:
        logger.info("LMDB does not exist, starting fresh")
    
    txn = env.begin(write=True)
    count = 0
    ref_count = 0
    skipped_no_patch = 0
    skipped_already_processed = 0
    skipped_error = 0
    skipped_not_file = 0
    skipped_not_tif = 0

    # Index patches by patch prefix, storing band files for each patch
    logger.info("=" * 60)
    logger.info("Phase 1: Indexing band files from S1 and S2 directories")
    logger.info("=" * 60)
    
    # Try to load existing index map
    patch_index = load_index_map(index_map_path)
    
    if patch_index is None:
        # Index map doesn't exist, create it by scanning directories
        logger.info("Index map not found. Creating new index by scanning directories...")
        patch_index = defaultdict(dict)
        s1_count = 0
        s2_count = 0
        
        logger.info(f"Scanning S1 directory: {s1_dir}")
        s1_pattern = os.path.join(s1_dir, "**", "*.tif")
        logger.debug(f"Using glob pattern: {s1_pattern}")
        
        for file_path in tqdm(glob.iglob(s1_pattern, recursive=True), desc="Indexing S1 files", unit="files"):
            filename = os.path.basename(file_path)
            patch_prefix, band_name = extract_patch_prefix_and_band(filename)
            
            if band_name is None:
                logger.debug(f"Skipping file without band suffix: {filename}")
                continue
            
            # Get patch ID (directory name) for consistency check
            patch_dir = os.path.basename(os.path.dirname(file_path))
            patch_index[patch_prefix][band_name] = file_path
            s1_count += 1
            
            if test_mode and max_index_files and s1_count >= max_index_files:
                logger.info(f"Reached MAX_INDEX_FILES ({max_index_files}). Stopping indexing.")
                break
        
        if not (test_mode and max_index_files and s1_count >= max_index_files):
            logger.info(f"Scanning S2 directory: {s2_dir}")
            s2_pattern = os.path.join(s2_dir, "**", "*.tif")
            logger.debug(f"Using glob pattern: {s2_pattern}")
            
            for file_path in tqdm(glob.iglob(s2_pattern, recursive=True), desc="Indexing S2 files", unit="files"):
                filename = os.path.basename(file_path)
                patch_prefix, band_name = extract_patch_prefix_and_band(filename)
                
                if band_name is None:
                    logger.debug(f"Skipping file without band suffix: {filename}")
                    continue
                
                # S2 bands take precedence (overwrite S1 if same patch_prefix exists)
                patch_index[patch_prefix][band_name] = file_path
                s2_count += 1
                
                if test_mode and max_index_files and (s1_count + s2_count) >= max_index_files:
                    logger.info(f"Reached MAX_INDEX_FILES ({max_index_files}). Stopping indexing.")
                    break
        
        logger.info(f"Indexed {s1_count} files from S1 directory")
        logger.info(f"Indexed {s2_count} files from S2 directory")
        logger.info(f"Total unique patches: {len(patch_index)}")
        
        # Save the index map for future use
        save_index_map(patch_index, index_map_path)
    else:
        logger.info("Successfully loaded index map from cache. Skipping directory scan.")
        logger.info(f"Total unique patches: {len(patch_index)}")

    # Stream decompress the reference tar.zst
    logger.info("=" * 60)
    logger.info("Phase 2: Processing patches and reference maps")
    logger.info("=" * 60)
    logger.info(f"Starting decompression process: {reference_tar_zst}")
    p = subprocess.Popen(["pzstd", "-d", "-c", reference_tar_zst], stdout=subprocess.PIPE)
    tf = tarfile.open(fileobj=p.stdout, mode="r|*")  # streaming mode
    logger.info("Tar file opened, starting to iterate members...")

    tar_member_count = 0
    
    for member in tf:
        tar_member_count += 1
        if tar_member_count % 1000 == 0:
            logger.debug(f"Processed {tar_member_count} tar members...")
            
        if not member.isfile():
            skipped_not_file += 1
            logger.debug(f"Skipping non-file member: {member.name}")
            continue
        name = os.path.basename(member.name)
        if not name.endswith(".tif"):
            skipped_not_tif += 1
            logger.debug(f"Skipping non-TIF file: {name}")
            continue
        
        # Extract patch prefix from reference map filename
        # Format: <patch_prefix>_reference_map.tif
        basename = os.path.splitext(name)[0]
        if basename.endswith("_reference_map"):
            patch_prefix = basename[:-len("_reference_map")]
        else:
            # Try to extract patch prefix (remove _reference_map if present, otherwise use whole name)
            patch_prefix = basename.replace("_reference_map", "")
        
        # Optimization: Check if patch_prefix is in patch_index BEFORE extracting/decompressing
        # This avoids unnecessary decompression for patches not in our subset
        if patch_prefix not in patch_index:
            skipped_no_patch += 1
            if skipped_no_patch <= 10 or skipped_no_patch % 100 == 0:
                logger.debug(f"Skipping {patch_prefix} (not in patch_index/subset) - total skipped: {skipped_no_patch}")
            # Skip the file content in the tar stream (don't extract/decompress)
            # The tar library will automatically advance past this member when we continue
            continue
        
        # Check if reference map is already processed (resume functionality)
        if patch_prefix in existing_ref_maps:
            skipped_already_processed += 1
            if skipped_already_processed <= 10 or skipped_already_processed % 100 == 0:
                logger.debug(f"Skipping {patch_prefix} (reference map already processed) - total skipped: {skipped_already_processed}")
            # Still process patch if not already processed
            if patch_prefix not in processed_patches and patch_prefix in patch_index:
                # Process patch bands
                try:
                    logger.info(f"Processing patch (reference map already exists): {patch_prefix}")
                    bands_dict = {}
                    for band_name, band_path in patch_index[patch_prefix].items():
                        try:
                            band_array = read_band_file(band_path)
                            bands_dict[band_name] = band_array
                        except Exception as e:
                            logger.warning(f"Failed to read band {band_name} from {band_path}: {e}")
                            continue
                    
                    if bands_dict:
                        patch_key = patch_prefix.encode("utf-8")
                        patch_safetensors = create_safetensors_bytes(bands_dict)
                        txn.put(patch_key, patch_safetensors)
                        count += 1
                        processed_patches.add(patch_prefix)
                        
                        if count % 100 == 0:
                            logger.info(f"Processed {count} patches successfully...")
                        
                        if count % BATCH_SIZE == 0:
                            txn.commit()
                            txn = env.begin(write=True)
                            logger.info(f"✓ Committed batch: {count} patches to LMDB")
                except Exception as e:
                    skipped_error += 1
                    logger.error(f"Skipping {patch_prefix} due to error: {e}", exc_info=True)
            continue
        
        # Only extract and read if we have the corresponding patch files
        f = tf.extractfile(member)
        if f is None:
            logger.warning(f"Could not extract file for member: {member.name}")
            continue
        
        ref_bytes = f.read()
        
        try:
            # Read reference map as numpy array
            ref_array = read_reference_map(ref_bytes)
            
            # Store reference map separately with "Data" key
            ref_key = f"{patch_prefix}_reference_map".encode("utf-8")
            ref_safetensors = create_safetensors_bytes({"Data": ref_array})
            txn.put(ref_key, ref_safetensors)
            ref_count += 1
            existing_ref_maps.add(patch_prefix)
            
            # Process patch bands if not already processed
            if patch_prefix not in processed_patches:                
                # Read all band files for this patch
                logger.info(f"Processing patch: {patch_prefix}")
                bands_dict = {}
                for band_name, band_path in patch_index[patch_prefix].items():
                    try:
                        band_array = read_band_file(band_path)
                        bands_dict[band_name] = band_array
                    except Exception as e:
                        logger.warning(f"Failed to read band {band_name} from {band_path}: {e}")
                        continue
                
                if bands_dict:
                    # Store patch bands as safetensors
                    patch_key = patch_prefix.encode("utf-8")
                    patch_safetensors = create_safetensors_bytes(bands_dict)
                    txn.put(patch_key, patch_safetensors)
                    count += 1
                    processed_patches.add(patch_prefix)
                    
                    if count % 100 == 0:
                        logger.info(f"Processed {count} patches successfully...")
                    
                    if count % BATCH_SIZE == 0:
                        txn.commit()
                        txn = env.begin(write=True)
                        logger.info(f"✓ Committed batch: {count} patches to LMDB")
                        elapsed = datetime.now() - start_time
                        rate = count / elapsed.total_seconds() if elapsed.total_seconds() > 0 else 0
                        logger.info(f"  Elapsed time: {elapsed}, Rate: {rate:.2f} patches/sec")
                
                # Check if we've reached max tiles in test mode
                if test_mode and max_tiles and count >= max_tiles:
                    logger.warning(f"Reached MAX_TILES ({max_tiles}). Stopping processing.")
                    break
                    
        except Exception as e:
            skipped_error += 1
            logger.error(f"Skipping {patch_prefix} due to error: {e}", exc_info=True)
            continue
        
        # Check max tiles after loop iteration (including skipped items)
        if test_mode and max_tiles and count >= max_tiles:
            logger.warning(f"Reached MAX_TILES ({max_tiles}). Stopping tar file processing.")
            break

    # Process any remaining patches that weren't processed from tar file
    logger.info("=" * 60)
    logger.info("Phase 3: Processing remaining patches")
    logger.info("=" * 60)
    remaining_patches = set(patch_index.keys()) - processed_patches
    if remaining_patches:
        logger.info(f"Processing {len(remaining_patches)} remaining patches...")
        for patch_prefix in tqdm(sorted(remaining_patches), desc="Processing remaining patches", unit="patches"):
            if test_mode and max_tiles and count >= max_tiles:
                break
                
            try:
                # Read all band files for this patch
                bands_dict = {}
                for band_name, band_path in patch_index[patch_prefix].items():
                    try:
                        band_array = read_band_file(band_path)
                        bands_dict[band_name] = band_array
                    except Exception as e:
                        logger.warning(f"Failed to read band {band_name} from {band_path}: {e}")
                        continue
                
                if bands_dict:
                    # Store patch bands as safetensors
                    patch_key = patch_prefix.encode("utf-8")
                    patch_safetensors = create_safetensors_bytes(bands_dict)
                    txn.put(patch_key, patch_safetensors)
                    count += 1
                    processed_patches.add(patch_prefix)
                    
                    if count % 100 == 0:
                        logger.info(f"Processed {count} patches successfully...")
                    
                    if count % BATCH_SIZE == 0:
                        txn.commit()
                        txn = env.begin(write=True)
                        logger.info(f"✓ Committed batch: {count} patches to LMDB")
                        elapsed = datetime.now() - start_time
                        rate = count / elapsed.total_seconds() if elapsed.total_seconds() > 0 else 0
                        logger.info(f"  Elapsed time: {elapsed}, Rate: {rate:.2f} patches/sec")
            except Exception as e:
                skipped_error += 1
                logger.error(f"Skipping {patch_prefix} due to error: {e}", exc_info=True)
                continue
    else:
        logger.info("No remaining patches to process.")

    logger.info("=" * 60)
    logger.info("Finalizing LMDB...")
    logger.info("=" * 60)
    txn.commit()
    logger.debug("Final transaction committed")
    env.sync()
    logger.debug("LMDB synchronized to disk")
    env.close()
    logger.debug("LMDB environment closed")
    p.wait()
    
    elapsed_time = datetime.now() - start_time
    logger.info("=" * 60)
    logger.info("BENv2 LMDB build completed!")
    logger.info("=" * 60)
    logger.info(f"Total patches processed: {count}")
    logger.info(f"Total reference maps processed: {ref_count}")
    logger.info(f"Total time: {elapsed_time}")
    if elapsed_time.total_seconds() > 0:
        logger.info(f"Average rate: {count / elapsed_time.total_seconds():.2f} patches/sec")
    logger.info("Statistics:")
    logger.info(f"  Successfully processed patches: {count}")
    logger.info(f"  Successfully processed reference maps: {ref_count}")
    logger.info(f"  Skipped (no patch in index): {skipped_no_patch}")
    logger.info(f"  Skipped (already processed): {skipped_already_processed}")
    logger.info(f"  Skipped (errors): {skipped_error}")
    logger.info(f"  Skipped (not file): {skipped_not_file}")
    logger.info(f"  Skipped (not TIF): {skipped_not_tif}")
    logger.info(f"Total tar members examined: {tar_member_count}")
    logger.info("=" * 60)

# ------------------------------
# MAIN
# ------------------------------
if __name__ == "__main__":
    logger.info("Script started")
    try:
        build_benv2_lmdb(
            S1_DIR, S2_DIR, REFERENCE_TARZST, LMDB_PATH, INDEX_MAP_PATH,
            test_mode=TEST_MODE,
            max_tiles=MAX_TILES if TEST_MODE else None,
            max_index_files=MAX_INDEX_FILES if TEST_MODE else None
        )
        logger.info("Script completed successfully")
    except KeyboardInterrupt:
        logger.warning("Script interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.critical(f"Script failed with error: {e}", exc_info=True)
        sys.exit(1)
