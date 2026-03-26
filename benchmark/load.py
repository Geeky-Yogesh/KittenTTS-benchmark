import pyarrow.parquet as pq
import os
import glob

def load_dataset():
    """Load all parquet files from benchmark/data directory"""
    
    # Get all parquet files in the data directory
    data_dir = "/home/manoj/Documents/Kitten-TTS/KittenTTS/benchmark/data"
    parquet_files = glob.glob(os.path.join(data_dir, "*.parquet"))
    
    if not parquet_files:
        print(f"No parquet files found in {data_dir}")
        return None
    
    print(f"Found {len(parquet_files)} parquet files:")
    for file in parquet_files:
        print(f"  - {os.path.basename(file)}")
    
    # Load all parquet files
    all_data = []
    for file_path in parquet_files:
        print(f"Loading {os.path.basename(file_path)}...")
        table = pq.read_table(file_path)
        df = table.to_pandas()
        all_data.append(df)
    
    # Combine all data
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"Combined dataset shape: {combined_df.shape}")
        return combined_df
    else:
        print("No data loaded")
        return None

def save_dataset(df, filename="combined_dataset.parquet"):
    """Save dataframe to parquet file"""
    output_path = f"/home/manoj/Documents/Kitten-TTS/KittenTTS/benchmark/data/{filename}"
    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_path)
    print(f"Saved to {output_path}")

# Required imports for pandas and pyarrow
import pandas as pd
import pyarrow as pa
