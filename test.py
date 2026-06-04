import os
import torch.nn.functional as F
# STRICT CPU ENFORCEMENT
# This must be set before importing torch or fastai.
# It hides all GPUs, making it impossible for CUDA to be initialized.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pandas as pd
import torch
from fastai.vision.all import (CategoryBlock, ColReader, DataBlock,
                               ImageBlock, Normalize, RandomSplitter,
                               RegressionBlock, imagenet_stats, default_device)

from src.dataloader import get_train_val_test_df
from src.model.mapfaster import MAPFASTER
from src.transform import get_item_tfms
from src.utils import fix_random_seed

# Explicitly tell fastai to default to CPU
default_device(False)

def main():
    # 1. Configuration required to initialize the model
    # Batch size is set to 2 so you can clearly see the (Batch, Features) tensor shape
    config = {
        "batch_size": 2, 
        "encoder_se_reduction": 2,
        "encoder_body_channels": 4,
        "encoder_head_channels": 2,
        "encoder_dropout": 0,
        "block0_se_reduction": 4,
        "block0_body_in_channels": 8,
        "block0_body_out_channels": 16,
        "block0_head_channels": 8,
        "block0_dropout": 0,
        "predictor0_dropout": 0,
        "predictor0_linear_channels": 512,
    }

    SEED = 12345
    fix_random_seed(SEED)

    image_size = (320, 320)
    train_ratio = 0.8
    val_ratio = 0.1

    # 2. Load the DataFrame
    print("Loading dataframes...")
    df_train, df_val, df_test = get_train_val_test_df(
        maps_analytics_fpath="dataset/dataframes/maps_analytics.csv",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=SEED,
    )

    # 3. Setup the FastAI DataBlock
    dblock: DataBlock = DataBlock(
        blocks=(
            ImageBlock, CategoryBlock, RegressionBlock, RegressionBlock,
            CategoryBlock, RegressionBlock, RegressionBlock, RegressionBlock, RegressionBlock
        ),
        n_inp=1,
        get_x=ColReader("map_name", pref="dataset/images/", suff=".png"),
        get_y=[
            ColReader("y1"), ColReader("y2"), ColReader("y3"), ColReader("map_class"),
            ColReader("bcp_runtime"), ColReader("cbs_runtime"),
            ColReader("cbsh_runtime"), ColReader("sat_runtime"),
        ],
        splitter=RandomSplitter(
            valid_pct=1 - (train_ratio / (train_ratio + val_ratio)),
            seed=SEED,
        ),
        item_tfms=get_item_tfms(im_size=image_size),
        batch_tfms=Normalize.from_stats(*imagenet_stats),
    )

    # 4. Create the Dataloaders
    print("Building dataloaders (CPU ONLY)...")
    dls = dblock.dataloaders(
        pd.concat([df_train, df_val]),
        shuffle=True,
        bs=config["batch_size"],
        drop_last=True,
        device=torch.device('cpu') # Explicit CPU assignment
    )

    # 5. Initialize the Model
    print("Initializing MAPFASTER model...")
    model = MAPFASTER.init_from_config(config)
    model.load_state_dict(torch.load('models/_dummy-QBBaiFLWwa2TLpqTqexZLQ_6.pth', map_location=torch.device('cpu')))
    model.to('cpu') # Ensure model is on CPU
    model.eval() # Turn off dropout/batchnorm updates for a pure forward pass

    # 6. Extract a single batch of data
    # dls.one_batch() returns a tuple of (inputs, target1, target2, ...)
    batch = dls.one_batch()
    inputs = batch[0].to('cpu') # Ensure inputs are on CPU

    # 7. Run the forward pass
    print("Running forward pass...")
    with torch.no_grad():
        raw_output_nodes = model(inputs)
        
        # Apply softmax across dimension 1 (so the 4 nodes for each image sum to 1.0)
        softmax_nodes = F.softmax(raw_output_nodes, dim=1)

    # 8. Print the results
    print("\n" + "="*40)
    print("EXPECTED INPUT SHAPE: torch.Size([2, 3, 320, 320])")
    print(f"ACTUAL INPUT SHAPE:   {inputs.shape}\n")
    
    print("RAW OUTPUT NODE VALUES:")
    print(raw_output_nodes)
    
    print("\nSOFTMAXED NODE VALUES (Probabilities summing to 1):")
    print(softmax_nodes)
    
    print(f"\nFINAL OUTPUT SHAPE:   {softmax_nodes.shape}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()