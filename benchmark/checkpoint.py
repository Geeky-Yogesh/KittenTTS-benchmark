import json
import os
import pandas as pd
from datetime import datetime

class CheckpointManager:
    def __init__(self, checkpoint_dir="output"):  # Fixed default to match your setup
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_file = os.path.join(checkpoint_dir, "checkpoint.json")
        self.results_file = os.path.join(checkpoint_dir, "benchmark_results.parquet")
        
    def save_checkpoint(self, current_index, total_samples, processed_samples, results_df):
        """Save current progress checkpoint with validation"""
        # Validate inputs
        if current_index < 0:
            raise ValueError("current_index cannot be negative")
        if total_samples <= 0:
            raise ValueError("total_samples must be positive")
        if processed_samples < 0:
            raise ValueError("processed_samples cannot be negative")
        
        # Ensure checkpoint doesn't exceed total samples
        current_index = min(current_index, total_samples)
        
        checkpoint_data = {
            "current_index": current_index,
            "total_samples": total_samples,
            "processed_samples": processed_samples,
            "timestamp": datetime.now().isoformat(),
            "last_checkpoint_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "version": "2.0"  # Add version to track changes
        }
        
        # Create backup of existing checkpoint
        if os.path.exists(self.checkpoint_file):
            backup_file = self.checkpoint_file + ".backup"
            try:
                with open(self.checkpoint_file, 'r') as src, open(backup_file, 'w') as dst:
                    dst.write(src.read())
            except Exception as e:
                print(f"Warning: Could not create backup: {e}")
        
        # Save checkpoint
        try:
            with open(self.checkpoint_file, 'w') as f:
                json.dump(checkpoint_data, f, indent=2)
            
            # Verify the checkpoint was saved correctly
            with open(self.checkpoint_file, 'r') as f:
                saved_data = json.load(f)
            
            if saved_data["current_index"] != current_index:
                raise ValueError("Checkpoint verification failed")
                
            print(f"✅ Checkpoint saved: {current_index}/{total_samples} samples processed")
            
        except Exception as e:
            print(f"❌ Error saving checkpoint: {e}")
            # Restore from backup if available
            if os.path.exists(backup_file):
                os.rename(backup_file, self.checkpoint_file)
                print("🔄 Restored checkpoint from backup")
            raise
        
        # Save results
        if not results_df.empty:
            try:
                results_df.to_parquet(self.results_file, index=False)
                print(f"💾 Results saved: {len(results_df)} rows")
            except Exception as e:
                print(f"⚠️  Warning: Could not save results to parquet: {e}")
        
        # Clean up backup
        if os.path.exists(backup_file):
            os.remove(backup_file)
        
    def load_checkpoint(self):
        """Load last checkpoint if exists with validation"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r') as f:
                    checkpoint_data = json.load(f)
                
                # Validate checkpoint data
                required_fields = ["current_index", "total_samples", "processed_samples", "timestamp", "last_checkpoint_time"]
                for field in required_fields:
                    if field not in checkpoint_data:
                        raise ValueError(f"Missing required field: {field}")
                
                # Validate data types and ranges
                current_index = checkpoint_data["current_index"]
                total_samples = checkpoint_data["total_samples"]
                processed_samples = checkpoint_data["processed_samples"]
                
                if not isinstance(current_index, int) or current_index < 0:
                    raise ValueError("Invalid current_index in checkpoint")
                if not isinstance(total_samples, int) or total_samples <= 0:
                    raise ValueError("Invalid total_samples in checkpoint")
                if not isinstance(processed_samples, int) or processed_samples < 0:
                    raise ValueError("Invalid processed_samples in checkpoint")
                if current_index > total_samples:
                    raise ValueError("current_index exceeds total_samples")
                
                print(f"🔄 Found checkpoint from {checkpoint_data['last_checkpoint_time']}")
                print(f"   Last processed: {current_index}/{total_samples}")
                print(f"   Processed samples: {processed_samples}")
                
                # Check for version info
                version = checkpoint_data.get("version", "1.0")
                print(f"   Checkpoint version: {version}")
                
                # Load results
                results_df = pd.DataFrame()
                if os.path.exists(self.results_file):
                    try:
                        results_df = pd.read_parquet(self.results_file)
                        print(f"   Loaded {len(results_df)} previous results from parquet")
                    except Exception as e:
                        print(f"   Warning: Could not load parquet results: {e}")
                        results_df = pd.DataFrame()
                
                return checkpoint_data, results_df
                
            except json.JSONDecodeError as e:
                print(f"❌ Error parsing checkpoint JSON: {e}")
                print("🗑️ Corrupted checkpoint will be cleared")
                self.clear_checkpoint()
                return None, pd.DataFrame()
            except Exception as e:
                print(f"❌ Error loading checkpoint: {e}")
                print("🗑️ Invalid checkpoint will be cleared")
                self.clear_checkpoint()
                return None, pd.DataFrame()
        else:
            print("🆕 No checkpoint found - starting fresh")
            return None, pd.DataFrame()
    
    def clear_checkpoint(self):
        """Clear checkpoint file"""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
            print("🗑️ Checkpoint cleared")
        
        if os.path.exists(self.results_file):
            os.remove(self.results_file)
            print("🗑️ Results file cleared")

def create_results_dataframe():
    """Create empty DataFrame for storing benchmark results"""
    columns = [
        'sample_id', 'split', 'original_index', 'text', 'voice', 'emotion', 
        'processing_time', 'audio_file', 'timestamp',
        'model_name', 'status', 'error_message'
    ]
    return pd.DataFrame(columns=columns)