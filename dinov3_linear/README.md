# DINOv3 Linear Classification for BigEarthNet v2.0

This module implements DINOv3-based linear probing for multi-label land cover classification on BigEarthNet v2.0.

## Key Features

- **Metadata-based splitting**: Uses the `split` column in metadata to ensure proper train/validation/test separation (no temporal overlap)
- **Modular design**: Separated into dataloader, model, training, and testing scripts
- **Full dataset support**: Can train on full dataset or use subsets for faster experimentation
- **Multi-label metrics**: Comprehensive evaluation metrics (F1, Jaccard, Hamming Loss, etc.)

## Structure

```
dinov3_linear/
├── dataloader.py    # Dataset classes and data loading utilities
├── model.py         # Model definitions (DINOv3 + linear classifier)
├── train.py         # Training script
├── test.py          # Testing/evaluation script
├── utils.py         # Metrics and utility functions
└── README.md        # This file
```

## Usage

### Training

**Start new training:**
```bash
python train.py \
    --data_dir /path/to/bigearthnet-v2 \
    --batch_size 8 \
    --num_epochs 10 \
    --lr 0.001 \
    --save_dir ./checkpoints
```

**Resume training from checkpoint:**
```bash
python train.py \
    --data_dir /path/to/bigearthnet-v2 \
    --batch_size 8 \
    --num_epochs 20 \
    --lr 0.001 \
    --save_dir ./checkpoints \
    --resume ./checkpoints/checkpoint_epoch_5.pt
```

**Arguments:**
- `--data_dir`: Base directory containing `metadata.parquet` and `BigEarthNet-S2/` folder
- `--batch_size`: Batch size for training (default: 8)
- `--num_epochs`: Number of training epochs (default: 10)
- `--lr`: Learning rate (default: 0.001)
- `--num_workers`: Number of data loading workers (default: 4)
- `--train_subset_size`: Limit training samples (None for all)
- `--val_subset_size`: Limit validation samples (None for all)
- `--random_seed`: Random seed (default: 42)
- `--save_dir`: Directory to save checkpoints (default: ./checkpoints)
- `--resume`: Path to checkpoint to resume training from (optional)
- `--device`: Device to use (default: cuda)

### Testing

**Basic evaluation:**
```bash
python test.py \
    --data_dir /path/to/bigearthnet-v2 \
    --checkpoint ./checkpoints/best_model_epoch_X.pt \
    --batch_size 8
```

**With CSV export and visualizations:**
```bash
python test.py \
    --data_dir /path/to/bigearthnet-v2 \
    --checkpoint ./checkpoints/best_model_epoch_X.pt \
    --batch_size 8 \
    --save_csv \
    --save_viz \
    --num_viz_samples 20 \
    --output_dir ./test_results
```

**Arguments:**
- `--data_dir`: Base directory containing metadata and images
- `--checkpoint`: Path to trained model checkpoint (required)
- `--batch_size`: Batch size for evaluation (default: 8)
- `--test_subset_size`: Limit test samples (None for all)
- `--tune_threshold`: Tune threshold on validation set before testing
- `--output_dir`: Directory to save CSV and visualizations (default: ./test_results)
- `--save_csv`: Save predictions to CSV file
- `--save_viz`: Save sample visualizations
- `--num_viz_samples`: Number of samples to visualize (default: 20)
- `--device`: Device to use (default: cuda)

**Output Files:**
- `predictions.csv`: Contains ground truth, predictions, and probabilities for all test samples
- `visualizations/`: Directory containing sample images with ground truth and predicted labels

## How Data Splitting Works

Unlike random splitting, this implementation uses the **metadata `split` column** from BigEarthNet v2.0:

1. **Train split**: Uses patches where `metadata['split'] == 'train'`
2. **Validation split**: Uses patches where `metadata['split'] == 'validation'`
3. **Test split**: Uses patches where `metadata['split'] == 'test'`

This ensures:
- **No overlap** between train/val/test sets
- **Temporal separation**: The metadata splits are designed to avoid temporal overlap
- **Reproducibility**: Same splits across different runs

## Differences from Original Script

1. **Metadata-based splitting**: Uses `split` column instead of random 70/15/15 split
2. **Separated modules**: Code split into logical modules (dataloader, model, train, test)
3. **Full dataset by default**: Trains on all available data in each split (unless subset specified)
4. **Better checkpointing**: Saves best model based on validation loss

## Example Workflow

```bash
# 1. Train a model
python train.py \
    --data_dir /projects/SuperResolutionData/sihe.chen/remote_sensing \
    --batch_size 8 \
    --num_epochs 10 \
    --save_dir ./checkpoints

# 2. Resume training if interrupted (continues from last saved checkpoint)
python train.py \
    --data_dir /projects/SuperResolutionData/sihe.chen/remote_sensing \
    --batch_size 8 \
    --num_epochs 20 \
    --save_dir ./checkpoints \
    --resume ./checkpoints/checkpoint_epoch_5.pt

# 3. Evaluate on test set with CSV and visualizations
python test.py \
    --data_dir /projects/SuperResolutionData/sihe.chen/remote_sensing \
    --checkpoint ./checkpoints/best_model_epoch_10.pt \
    --save_csv \
    --save_viz \
    --num_viz_samples 20 \
    --output_dir ./test_results
```

## Checkpoint Resumption

The training script supports resuming from checkpoints:

- **Checkpoint format**: Each epoch saves `checkpoint_epoch_{N}.pt` with full training state
- **Best model**: Also saves `best_model_epoch_{N}.pt` when validation loss improves
- **Resume functionality**: Automatically restores:
  - Model weights
  - Optimizer state
  - Training history (train/val losses)
  - Best validation loss
  - Epoch number (continues from next epoch)

**Note**: When resuming, the `--num_epochs` parameter should be the total number of epochs you want to train (not remaining epochs). The script will continue from the checkpoint epoch until `num_epochs`.

## Requirements

- PyTorch
- transformers (Hugging Face)
- pandas
- numpy
- rasterio
- scikit-learn
- tqdm
- PIL (Pillow)

