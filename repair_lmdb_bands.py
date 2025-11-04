#!/usr/bin/env python3
"""
Validate and repair a BENv2 LMDB to ensure each patch contains the expected bands.

Expected bands are one of:
  - S2 (10 bands): B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12
  - S1 (2 bands):  VV,VH

The script infers which set applies per-patch from existing keys (or the index map).
If bands are missing and the index map provides file paths, it will read the
missing bands from disk and update the LMDB entry for that patch.

Usage:
  python repair_lmdb_bands.py \
    --lmdb /path/to/BENv2.lmdb \
    --index-map /path/to/BENv2_index.json \
    --dry-run

Remove --dry-run to apply fixes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple
import logging
import io

import lmdb
import rasterio
import numpy as np
from safetensors.numpy import load as safetensors_load
from safetensors.numpy import save as safetensors_save


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("repair_lmdb_bands")


S2_BANDS: List[str] = [
    "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
]
S1_BANDS: List[str] = ["VV", "VH"]


def load_index_map(index_map_path: Path) -> Dict[str, Dict[str, str]]:
    with open(index_map_path, 'r') as f:
        data = json.load(f)
    # Ensure mapping types
    return {patch_id: dict(bands) for patch_id, bands in data.items()}


def load_safetensors_from_bytes(b: bytes) -> Dict[str, np.ndarray]:
    # safetensors_load accepts a file-like; wrap bytes
    return safetensors_load(bytes(b))


def save_safetensors_to_bytes(tensors: Dict[str, np.ndarray]) -> bytes:
    # Ensure arrays are contiguous
    fixed = {}
    for k, arr in tensors.items():
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"Tensor for key {k} is not a numpy array: {type(arr)}")
        if not arr.flags['C_CONTIGUOUS']:
            arr = np.ascontiguousarray(arr)
        fixed[k] = arr
    return safetensors_save(fixed)


def read_band_file(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and repair LMDB band entries (auto-detect S1 vs S2 per patch)")
    parser.add_argument("--lmdb", required=True, help="Path to BENv2.lmdb")
    parser.add_argument("--index-map", required=True, help="Path to BENv2_index.json (band file paths)")
    parser.add_argument("--dry-run", action="store_true", help="Only report issues; do not modify LMDB")
    parser.add_argument("--mapsize", type=int, default=500 * 1024**3, 
                       help="LMDB mapsize in bytes (default: 500GB). Increase if you get MDB_MAP_FULL errors.")
    args = parser.parse_args()

    lmdb_path = Path(args.lmdb)
    index_map_path = Path(args.index_map)
    # No global expected set; decide per patch (S2 vs S1)

    if not lmdb_path.exists():
        logger.error(f"LMDB not found: {lmdb_path}")
        return 1
    if not index_map_path.exists():
        logger.error(f"Index map not found: {index_map_path}")
        return 1

    index_map = load_index_map(index_map_path)
    logger.info(f"Loaded index map with {len(index_map)} patches")

    # Open LMDB with large mapsize to accommodate growing entries
    env = lmdb.open(
        str(lmdb_path), 
        readonly=False, 
        lock=True, 
        readahead=False,
        map_size=args.mapsize
    )
    logger.info(f"Opened LMDB with mapsize: {args.mapsize / (1024**3):.2f} GB")
    
    fixed_patches = 0
    missing_unfixable = 0
    checked_patches = 0

    # First pass: read-only to identify patches that need fixing
    patches_to_fix = []
    with env.begin(write=False) as read_txn:
        cursor = read_txn.cursor()
        for key, value in cursor:
            try:
                key_str = key.decode('utf-8')
            except Exception:
                continue
            if key_str.endswith("_reference_map"):
                continue  # skip reference maps

            patch_id = key_str
            checked_patches += 1

            try:
                tensors = load_safetensors_from_bytes(value)
            except Exception as e:
                logger.warning(f"Patch {patch_id}: failed to load safetensors: {e}")
                continue

            present_set = set(tensors.keys())
            # Infer expected band family
            has_s2_like = any(k.startswith('B') for k in present_set)
            has_s1_like = any(k in {"VV", "VH"} for k in present_set)
            expected: List[str]
            if has_s2_like and not has_s1_like:
                expected = S2_BANDS
            elif has_s1_like and not has_s2_like:
                expected = S1_BANDS
            else:
                # Fall back to index map to infer
                band_paths = index_map.get(patch_id, {})
                bands_from_index = set(band_paths.keys())
                if any(b.startswith('B') for b in bands_from_index):
                    expected = S2_BANDS
                elif any(b in {"VV", "VH"} for b in bands_from_index):
                    expected = S1_BANDS
                else:
                    logger.info(f"Patch {patch_id}: cannot infer S1/S2; skipping")
                    continue

            missing = [b for b in expected if b not in present_set]
            if not missing:
                continue

            logger.info(f"Patch {patch_id}: missing bands {missing}")
            # Try to load missing bands using index map
            band_paths = index_map.get(patch_id)
            if band_paths is None:
                logger.warning(f"Patch {patch_id}: not in index map; cannot repair")
                missing_unfixable += 1
                continue

            # Store patch info for fixing in separate transaction
            patches_to_fix.append((key, patch_id, tensors, missing, band_paths))

    # Second pass: fix patches in separate transactions to avoid long-running transaction issues
    for key, patch_id, tensors, missing, band_paths in patches_to_fix:
        repaired = False
        for band in list(missing):
            path_str = band_paths.get(band)
            if not path_str:
                continue
            path = Path(path_str)
            if not path.exists():
                continue
            try:
                arr = read_band_file(path)
                tensors[band] = arr
                repaired = True
                logger.info(f"  + Added band {band} from {path}")
            except Exception as e:
                logger.warning(f"  - Failed to read band {band} from {path}: {e}")

        # If we added any bands, write back in a separate transaction
        if repaired and not args.dry_run:
            try:
                new_bytes = save_safetensors_to_bytes(tensors)
                # Use separate write transaction for each patch to avoid long-running transaction issues
                with env.begin(write=True) as write_txn:
                    write_txn.put(key, new_bytes)
                fixed_patches += 1
                if fixed_patches % 100 == 0:
                    logger.info(f"Progress: fixed {fixed_patches} patches so far...")
            except Exception as e:
                logger.error(f"Patch {patch_id}: failed to write updated entry: {e}")
                missing_unfixable += 1
        elif repaired and args.dry_run:
            fixed_patches += 1  # count as would-fix
        else:
            missing_unfixable += 1

    env.sync()
    env.close()

    logger.info(f"Checked patches: {checked_patches}")
    logger.info(f"Patches repaired (or would repair in dry-run): {fixed_patches}")
    logger.info(f"Patches with missing bands not fixable: {missing_unfixable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


