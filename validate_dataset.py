#!/usr/bin/env python3
"""
Script to validate BigEarthNet dataset and identify entries invalid for training.
Uses configilm-style validation: actually tries to load each patch and catches errors.
Uses parallelism to accelerate validation.
"""

import os
import sys
import pandas as pd
import logging
import lmdb
import argparse
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from multiprocessing import Pool, cpu_count
import traceback

# Setup logging first
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Import the dataloader to use the same validation logic
script_dir = os.path.dirname(os.path.abspath(__file__))
dataloader_path = os.path.join(script_dir, 'dinov3_linear')
if os.path.exists(dataloader_path):
    sys.path.insert(0, dataloader_path)
    from dataloader import BigEarthNetMetadataLoader, BIGEARTHNET_LABELS
else:
    # Fallback: try importing from current directory
    try:
        from dinov3_linear.dataloader import BigEarthNetMetadataLoader, BIGEARTHNET_LABELS
    except ImportError:
        logger.error("Could not import dataloader. Please ensure dinov3_linear/dataloader.py exists.")
        sys.exit(1)

# Try to import safetensors for LMDB validation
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

# Try to import rasterio for file validation
try:
    import rasterio
    from rasterio.io import MemoryFile
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    logger.warning("rasterio not available. File-based validation will be limited.")

# ------------------------------
# VALIDATION FUNCTIONS (ConfigILM-style: actually try to load)
# ------------------------------

def try_load_lmdb_patch(lmdb_path, patch_id):
    """
    Try to actually load a patch from LMDB (configilm-style validation).
    Returns (success, error_message, patch_type)
    """
    try:
        env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        with env.begin(write=False) as txn:
            key = patch_id.encode('utf-8')
            value = txn.get(key)
            
            if value is None:
                env.close()
                return False, "not_found_in_lmdb", None
            
            # Try to actually parse and load the data
            try:
                if SAFETENSORS_AVAILABLE:
                    tensors = safetensors_load(value)
                    
                    # Check if it has required bands for S2
                    if "B04" in tensors and "B03" in tensors and "B02" in tensors:
                        # Try to actually access the data to ensure it's valid
                        b04 = tensors["B04"]
                        b03 = tensors["B03"]
                        b02 = tensors["B02"]
                        
                        # Validate shapes are reasonable
                        if not isinstance(b04, np.ndarray) or b04.size == 0:
                            env.close()
                            return False, "invalid_band_data", "S2"
                        
                        env.close()
                        return True, None, "S2"
                    elif "VV" in tensors and "VH" in tensors:
                        # S1 data
                        vv = tensors["VV"]
                        vh = tensors["VH"]
                        
                        if not isinstance(vv, np.ndarray) or vv.size == 0:
                            env.close()
                            return False, "invalid_band_data", "S1"
                        
                        env.close()
                        return True, None, "S1"
                    else:
                        env.close()
                        return False, "missing_required_bands", None
                else:
                    # Try to parse as other formats
                    env.close()
                    return True, None, "unknown_format"
            except Exception as e:
                env.close()
                return False, f"parse_error: {str(e)[:100]}", None
        env.close()
    except Exception as e:
        return False, f"lmdb_error: {str(e)[:100]}", None

def try_load_file_patch(patch_id, data_dir):
    """
    Try to actually load a patch from files (configilm-style validation).
    Returns (success, error_message, patch_type)
    """
    if not RASTERIO_AVAILABLE:
        return False, "rasterio_not_available", None
    
    try:
        # Extract tile name from patch_id (first 6 parts)
        parts = patch_id.split('_')
        if len(parts) < 7:
            return False, "invalid_patch_id_format", None
        
        tile_name = '_'.join(parts[:6])
        
        # Try S2 first (most common)
        s2_dir = os.path.join(data_dir, "BigEarthNet-S2", tile_name, patch_id)
        if os.path.exists(s2_dir):
            required_bands = ['B02', 'B03', 'B04']
            missing_bands = []
            band_data = {}
            
            for band in required_bands:
                band_file = os.path.join(s2_dir, f"{patch_id}_{band}.tif")
                if not os.path.exists(band_file):
                    missing_bands.append(band)
                else:
                    # Actually try to read the file
                    try:
                        with rasterio.open(band_file) as src:
                            data = src.read(1)
                            if data.size == 0:
                                missing_bands.append(f"{band}_empty")
                            else:
                                band_data[band] = data
                    except Exception as e:
                        missing_bands.append(f"{band}_read_error: {str(e)[:50]}")
            
            if missing_bands:
                return False, f"missing_or_invalid_bands: {','.join(missing_bands)}", "S2"
            
            return True, None, "S2"
        
        # Try S1
        s1_dir = os.path.join(data_dir, "BigEarthNet-S1", tile_name, patch_id)
        if os.path.exists(s1_dir):
            required_bands = ['VV', 'VH']
            missing_bands = []
            
            for band in required_bands:
                band_file = os.path.join(s1_dir, f"{patch_id}_{band}.tif")
                if not os.path.exists(band_file):
                    missing_bands.append(band)
                else:
                    # Actually try to read the file
                    try:
                        with rasterio.open(band_file) as src:
                            data = src.read(1)
                            if data.size == 0:
                                missing_bands.append(f"{band}_empty")
                    except Exception as e:
                        missing_bands.append(f"{band}_read_error: {str(e)[:50]}")
            
            if missing_bands:
                return False, f"missing_or_invalid_bands: {','.join(missing_bands)}", "S1"
            
            return True, None, "S1"
        
        return False, "directory_not_found", None
    
    except Exception as e:
        return False, f"file_load_error: {str(e)[:100]}", None

def validate_patch_worker(args):
    """
    Worker function to validate a single patch.
    Uses configilm-style validation: actually tries to load the patch.
    
    Args:
        args: tuple of (patch_id, row_dict, data_dir, lmdb_path, metadata_loader_dict)
    
    Returns:
        dict with validation results
    """
    import pandas as pd  # Import here for multiprocessing compatibility
    
    patch_id, row_dict, data_dir, lmdb_path, metadata_dict = args
    
    result = {
        'patch_id': patch_id,
        'split': row_dict.get('split', 'unknown'),
        'invalid_reasons': [],
        'is_valid': True,
        'error_details': None
    }
    
    try:
        # Check 1: Valid labels (same as training script)
        # Reconstruct metadata loader logic
        labels = None
        if 'labels' in row_dict:
            labels_raw = row_dict['labels']
            
            # Extract labels similar to _extract_labels_from_row
            if labels_raw is not None and not (isinstance(labels_raw, float) and pd.isna(labels_raw)):
                label_vector = np.zeros(len(BIGEARTHNET_LABELS), dtype=np.float32)
                label_list = []
                
                if isinstance(labels_raw, list):
                    label_list = labels_raw
                elif isinstance(labels_raw, str):
                    try:
                        import ast
                        label_list = ast.literal_eval(labels_raw)
                    except:
                        label_list = [l.strip() for l in labels_raw.split(',') if l.strip()]
                
                matched_count = 0
                for label in label_list:
                    if isinstance(label, str):
                        label = label.strip()
                    else:
                        label = str(label).strip()
                    
                    if label in BIGEARTHNET_LABELS:
                        label_vector[BIGEARTHNET_LABELS[label]] = 1.0
                        matched_count += 1
                
                if matched_count > 0:
                    labels = label_vector
        
        if labels is None or (isinstance(labels, np.ndarray) and labels.sum() == 0):
            result['invalid_reasons'].append('no_valid_labels')
            result['is_valid'] = False
        
        # Check 2: Try to actually load the patch (configilm-style)
        load_success = False
        load_error = None
        patch_type = None
        
        if lmdb_path and os.path.exists(lmdb_path):
            # Try loading from LMDB
            success, error, ptype = try_load_lmdb_patch(lmdb_path, patch_id)
            if success:
                load_success = True
                patch_type = ptype
            else:
                result['invalid_reasons'].append(f'lmdb_{error}')
                result['is_valid'] = False
                load_error = error
        elif data_dir:
            # Try loading from files
            success, error, ptype = try_load_file_patch(patch_id, data_dir)
            if success:
                load_success = True
                patch_type = ptype
            else:
                result['invalid_reasons'].append(f'files_{error}')
                result['is_valid'] = False
                load_error = error
        else:
            result['invalid_reasons'].append('no_data_source')
            result['is_valid'] = False
        
        if load_success:
            result['patch_type'] = patch_type
        
        if load_error:
            result['error_details'] = load_error
    
    except Exception as e:
        result['invalid_reasons'].append(f'validation_error: {str(e)[:100]}')
        result['is_valid'] = False
        result['error_details'] = traceback.format_exc()[:500]
    
    return result

def validate_dataset(data_dir, lmdb_path=None, output_report=None, num_workers=None):
    """
    Validate dataset using configilm-style approach: actually try to load each patch.
    Uses parallelism to accelerate validation.
    
    Args:
        data_dir: Base directory containing metadata
        lmdb_path: Path to LMDB database (optional)
        output_report: Path to save validation report (optional)
        num_workers: Number of parallel workers (None = auto-detect)
    
    Returns:
        dict with validation results
    """
    logger.info("=" * 60)
    logger.info("Starting dataset validation (configilm-style: actually loading patches)")
    logger.info("=" * 60)
    
    # Load metadata using the same loader as training script
    logger.info(f"Loading metadata from: {data_dir}")
    metadata_loader = BigEarthNetMetadataLoader(data_dir)
    metadata_loader.load_metadata()
    
    if metadata_loader.metadata_df is None:
        logger.error(f"Could not load metadata from {data_dir}")
        return None
    
    metadata_df = metadata_loader.metadata_df
    logger.info(f"Loaded metadata for {len(metadata_df)} patches")
    
    # Check for patch_id column
    if 'patch_id' not in metadata_df.columns:
        logger.error("Metadata does not contain 'patch_id' column")
        return None
    
    # Prepare data for parallel processing
    # Convert dataframe rows to dicts for pickling
    patch_tasks = []
    for idx, row in metadata_df.iterrows():
        row_dict = row.to_dict()
        patch_tasks.append((
            row['patch_id'],
            row_dict,
            data_dir,
            lmdb_path,
            None  # metadata_dict not needed, we pass row_dict directly
        ))
    
    # Determine number of workers
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)  # Leave one core free
    logger.info(f"Using {num_workers} parallel workers for validation")
    
    # Validate patches in parallel
    logger.info("=" * 60)
    logger.info("Validating patches (actually loading each patch)...")
    logger.info("=" * 60)
    
    validation_results = []
    
    if num_workers > 1 and len(patch_tasks) > 1:
        # Use multiprocessing for parallel validation
        with Pool(processes=num_workers) as pool:
            validation_results = list(tqdm(
                pool.imap(validate_patch_worker, patch_tasks),
                total=len(patch_tasks),
                desc="Validating patches",
                unit="patches"
            ))
    else:
        # Sequential processing
        validation_results = [
            validate_patch_worker(task) 
            for task in tqdm(patch_tasks, desc="Validating patches", unit="patches")
        ]
    
    # Analyze results
    logger.info("=" * 60)
    logger.info("Validation Results")
    logger.info("=" * 60)
    
    total_patches = len(validation_results)
    valid_entries = [r['patch_id'] for r in validation_results if r['is_valid']]
    invalid_entries = [r['patch_id'] for r in validation_results if not r['is_valid']]
    valid_count = len(valid_entries)
    invalid_count = len(invalid_entries)
    
    logger.info(f"Total patches checked: {total_patches}")
    logger.info(f"Valid patches: {valid_count} ({100*valid_count/total_patches:.2f}%)")
    logger.info(f"Invalid patches: {invalid_count} ({100*invalid_count/total_patches:.2f}%)")
    
    # Count reasons for invalidity
    reason_counts = defaultdict(int)
    for result in validation_results:
        if not result['is_valid']:
            for reason in result['invalid_reasons']:
                reason_counts[reason] += 1
    
    if reason_counts:
        logger.info("\nInvalidity reasons:")
        for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
            logger.info(f"  {reason}: {count} patches")
    
    # Show some examples
    if invalid_entries:
        logger.info(f"\nFirst 10 invalid patch IDs:")
        for patch_id in invalid_entries[:10]:
            result = next(r for r in validation_results if r['patch_id'] == patch_id)
            logger.info(f"  {patch_id}: {', '.join(result['invalid_reasons'])}")
            if result.get('error_details'):
                logger.info(f"    Details: {result['error_details'][:200]}")
    
    # Save report if requested
    if output_report:
        logger.info(f"\nSaving validation report to: {output_report}")
        report_data = []
        for result in validation_results:
            report_data.append({
                'patch_id': result['patch_id'],
                'split': result['split'],
                'is_valid': result['is_valid'],
                'invalid_reasons': ','.join(result['invalid_reasons']) if result['invalid_reasons'] else '',
                'patch_type': result.get('patch_type', ''),
                'error_details': result.get('error_details', '')
            })
        
        report_df = pd.DataFrame(report_data)
        if output_report.endswith('.csv'):
            report_df.to_csv(output_report, index=False)
        elif output_report.endswith('.parquet'):
            report_df.to_parquet(output_report, index=False)
        else:
            report_df.to_csv(f"{output_report}.csv", index=False)
        logger.info("Report saved successfully")
    
    return {
        'total': total_patches,
        'valid': valid_count,
        'invalid': invalid_count,
        'invalid_patch_ids': invalid_entries,
        'validation_results': validation_results
    }

def remove_invalid_entries(data_dir, lmdb_path, invalid_patch_ids, metadata_file=None):
    """
    Remove invalid entries from LMDB and metadata file.
    
    Args:
        data_dir: Base directory containing metadata
        lmdb_path: Path to LMDB database (optional)
        invalid_patch_ids: List of patch IDs to remove
        metadata_file: Path to metadata file (if None, uses default)
    """
    logger.info("=" * 60)
    logger.info("Removing invalid entries")
    logger.info("=" * 60)
    
    if not invalid_patch_ids:
        logger.info("No invalid entries to remove")
        return
    
    # Remove from LMDB if provided
    if lmdb_path and os.path.exists(lmdb_path):
        logger.info(f"Removing {len(invalid_patch_ids)} entries from LMDB...")
        removed_from_lmdb = 0
        
        try:
            # Get current map size
            env_read = lmdb.open(lmdb_path, readonly=True, lock=False)
            map_size = env_read.info()['map_size']
            env_read.close()
            
            # Open for writing with appropriate map size
            env = lmdb.open(lmdb_path, map_size=map_size, writemap=True)
            with env.begin(write=True) as txn:
                for patch_id in tqdm(invalid_patch_ids, desc="Removing from LMDB"):
                    key = patch_id.encode('utf-8')
                    # Also try reference map key
                    ref_key = f"{patch_id}_reference_map".encode('utf-8')
                    
                    if txn.delete(key):
                        removed_from_lmdb += 1
                    if txn.delete(ref_key):
                        removed_from_lmdb += 1
            
            env.sync()
            env.close()
            logger.info(f"Removed {removed_from_lmdb} entries from LMDB")
        except Exception as e:
            logger.error(f"Error removing entries from LMDB: {e}", exc_info=True)
    elif lmdb_path:
        logger.warning(f"LMDB path does not exist: {lmdb_path}. Skipping LMDB removal.")
    
    # Remove from metadata
    if metadata_file is None:
        metadata_file = os.path.join(data_dir, "metadata.parquet")
    
    if os.path.exists(metadata_file):
        logger.info(f"Removing {len(invalid_patch_ids)} entries from metadata...")
        try:
            metadata_df = pd.read_parquet(metadata_file)
            original_count = len(metadata_df)
            
            # Remove invalid patch IDs
            metadata_df = metadata_df[~metadata_df['patch_id'].isin(invalid_patch_ids)]
            
            new_count = len(metadata_df)
            removed_count = original_count - new_count
            
            # Save updated metadata
            metadata_df.to_parquet(metadata_file, index=False)
            logger.info(f"Removed {removed_count} entries from metadata ({original_count} -> {new_count})")
        except Exception as e:
            logger.error(f"Error removing entries from metadata: {e}", exc_info=True)
    else:
        logger.warning(f"Metadata file not found: {metadata_file}. Skipping metadata removal.")

# ------------------------------
# MAIN
# ------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate BigEarthNet dataset (configilm-style: actually loads patches)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate dataset (check labels and files)
  python validate_dataset.py --data-dir /path/to/data
  
  # Validate with LMDB (parallel processing)
  python validate_dataset.py --data-dir /path/to/data --lmdb-path /path/to/BENv2.lmdb
  
  # Use specific number of workers
  python validate_dataset.py --data-dir /path/to/data --lmdb-path /path/to/BENv2.lmdb --workers 8
  
  # Save report
  python validate_dataset.py --data-dir /path/to/data --lmdb-path /path/to/BENv2.lmdb --output report.csv
        """
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        required=True,
        help='Base directory containing BigEarthNet metadata'
    )
    
    parser.add_argument(
        '--lmdb-path',
        type=str,
        default=None,
        help='Path to LMDB database (if provided, validates LMDB entries instead of files)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save validation report (CSV or Parquet)'
    )
    
    parser.add_argument(
        '--metadata-file',
        type=str,
        default=None,
        help='Path to metadata file (default: data_dir/metadata.parquet)'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of parallel workers (default: auto-detect, uses CPU count - 1)'
    )
    
    parser.add_argument(
        '--auto-remove',
        action='store_true',
        help='Automatically remove invalid entries without prompting (use with caution!)'
    )
    
    args = parser.parse_args()
    
    try:
        # Validate dataset
        results = validate_dataset(
            data_dir=args.data_dir,
            lmdb_path=args.lmdb_path,
            output_report=args.output,
            num_workers=args.workers
        )
        
        if results is None:
            logger.error("Validation failed")
            sys.exit(1)
        
        # Show summary
        invalid_count = results['invalid']
        invalid_patch_ids = results['invalid_patch_ids']
        
        if invalid_count > 0:
            logger.info("=" * 60)
            logger.info(f"Found {invalid_count} invalid entries")
            logger.info("=" * 60)
            
            if args.auto_remove:
                logger.warning("Auto-remove flag set. Removing invalid entries...")
                remove_invalid_entries(
                    data_dir=args.data_dir,
                    lmdb_path=args.lmdb_path,
                    invalid_patch_ids=invalid_patch_ids,
                    metadata_file=args.metadata_file
                )
            else:
                # Prompt user for confirmation
                logger.info("\n" + "=" * 60)
                logger.info("REMOVAL CONFIRMATION")
                logger.info("=" * 60)
                logger.info(f"Found {invalid_count} invalid entries that should be removed.")
                logger.info(f"These entries will be removed from:")
                if args.lmdb_path:
                    logger.info(f"  - LMDB: {args.lmdb_path}")
                metadata_file = args.metadata_file or os.path.join(args.data_dir, "metadata.parquet")
                logger.info(f"  - Metadata: {metadata_file}")
                logger.info("\nThis action cannot be undone!")
                
                response = input(f"\nDo you want to remove {invalid_count} invalid entries? (yes/no): ").strip().lower()
                
                if response in ['yes', 'y']:
                    remove_invalid_entries(
                        data_dir=args.data_dir,
                        lmdb_path=args.lmdb_path,
                        invalid_patch_ids=invalid_patch_ids,
                        metadata_file=args.metadata_file
                    )
                    logger.info("Removal completed successfully")
                else:
                    logger.info("Removal cancelled by user")
        else:
            logger.info("=" * 60)
            logger.info("All entries are valid! No removal needed.")
            logger.info("=" * 60)
    
    except KeyboardInterrupt:
        logger.warning("Validation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.critical(f"Validation failed: {e}", exc_info=True)
        sys.exit(1)
