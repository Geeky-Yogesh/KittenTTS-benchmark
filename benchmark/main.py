"""
KittenTTS — 5 parallel workers with checkpointing and batch processing
────────────────────────────────────────────────────────────────────────────
FEATURES:
- 5 parallel threads with individual model instances
- Batch size of 500 items
- Checkpointing every 20 items (resumable execution)
- Average inference time tracking
- Proper thread management using Python threading methods
"""

from kittentts import KittenTTS
from datasets import load_dataset, concatenate_datasets
import soundfile as sf
import pandas as pd
import threading
import queue
import random
import time
import os
import gc
import torch
import json
from pathlib import Path
from checkpoint import CheckpointManager

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_ID     = "KittenML/kitten-tts-mini-0.8"
SAMPLE_RATE  = 24000
N_WORKERS    = 5
BATCH_SIZE   = 500
CHECKPOINT_INTERVAL = 20  # Save checkpoint every 20 items
VOICES       = ["Bella", "Jasper", "Luna", "Bruno", "Rosie"]
OUTPUT_ROOT  = "output"
CHECKPOINT_DIR = OUTPUT_ROOT  # Use output directory for checkpoints
RESULTS_FILE = os.path.join(OUTPUT_ROOT, "results.json")  # JSON results file
RANDOM_SEED  = 42
# ───────────────────────────────────────────────────────────────────────────────


def create_results_dataframe():
    """Create empty DataFrame for storing benchmark results"""
    columns = [
        'sample_id', 'split', 'original_index', 'text', 'voice', 'emotion', 
        'processing_time', 'audio_file', 'timestamp',
        'model_name', 'status', 'error_message'
    ]
    return pd.DataFrame(columns=columns)


def load_json_results():
    """Load existing JSON results or create empty list."""
    if os.path.exists(RESULTS_FILE):
        try:
            with open(RESULTS_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading results: {e}")
    return []


def save_json_results(new_results, all_results=None):
    """Save results to JSON without duplicates."""
    if all_results is None:
        all_results = load_json_results()
    
    # Get existing sample IDs to avoid duplicates
    existing_ids = {result.get('sample_id') for result in all_results if 'sample_id' in result}
    
    # Only add results that don't already exist
    for result in new_results:
        if result.get('sample_id') not in existing_ids:
            all_results.append(result)
            existing_ids.add(result.get('sample_id'))
    
    # Save to file
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    with open(RESULTS_FILE, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"💾 Saved {len(new_results)} new results to {RESULTS_FILE}")
    return all_results


class WorkItem:
    """One unit of work pulled from the shared queue."""
    __slots__ = ("global_idx", "text", "out_path", "batch_idx", "item_in_batch")

    def __init__(self, global_idx, text, out_path, batch_idx, item_in_batch):
        self.global_idx    = global_idx
        self.text          = text
        self.out_path      = out_path
        self.batch_idx     = batch_idx
        self.item_in_batch = item_in_batch


def run_benchmark(dataset_df: pd.DataFrame):
    """
    Main orchestrator function that sets up threading and checkpointing.
    Creates threads that each run run_model() with worker-specific parameters.
    """
    print("🚀 Starting KittenTTS batch processing with checkpointing...")
    
    # Initialize checkpoint manager using the clean checkpoint.py logic
    checkpoint_manager = CheckpointManager(CHECKPOINT_DIR)
    
    # Load existing checkpoint if exists
    checkpoint_data, results_df = checkpoint_manager.load_checkpoint()
    
    # Calculate start position
    if checkpoint_data:
        start_index = checkpoint_data["current_index"] + 1
        print(f"🔄 Resuming from checkpoint: {start_index}/{checkpoint_data['total_samples']}")
    else:
        start_index = 1
        print("🆕 Starting fresh run")
    
    # Calculate total items and remaining items
    total_items = len(dataset_df)
    remaining_items = total_items - start_index + 1
    
    print(f"📊 Total items: {total_items}")
    print(f"📍 Starting from index: {start_index}")
    print(f"🔄 Remaining items: {remaining_items}")
    
    if remaining_items <= 0:
        print("✅ All items already processed!")
        return [], []
    
    # Create work queue and results queue
    work_queue = queue.Queue()
    results_queue = queue.Queue()
    
    # Fill work queue with remaining items
    items_added = 0
    batch_num = 1  # Initialize batch_num
    batch_dir = os.path.join(OUTPUT_ROOT, f"batch_{batch_num}")  # Initialize batch_dir
    
    for idx in range(start_index, total_items + 1):
        if idx % BATCH_SIZE == 1:  # New batch
            batch_num = (idx - 1) // BATCH_SIZE + 1
            batch_dir = os.path.join(OUTPUT_ROOT, f"batch_{batch_num}")
        
        row = dataset_df.iloc[idx - 1]  # DataFrame is 0-indexed
        filename = f"b{batch_num}_{idx:05d}_{row.get('split','x')}.wav"
        out_path = os.path.join(batch_dir, filename)
        
        work_item = WorkItem(idx, row["text"], out_path, batch_num, 
                           ((idx - 1) % BATCH_SIZE) + 1)
        work_queue.put(work_item)
        items_added += 1
    
    print(f"📦 Added {items_added} items to work queue")
    
    # Create and start 5 worker threads - each calls run_model as a thread
    threads = []
    print(f"🧵 Starting {N_WORKERS} worker threads...")
    
    for worker_id in range(1, N_WORKERS + 1):
        voice = VOICES[worker_id - 1]
        thread = threading.Thread(
            target=run_model,
            args=(dataset_df, worker_id, voice, work_queue, results_queue, 
                  checkpoint_manager, total_items),
            name=f"Worker-{worker_id}",
            daemon=False  # Keep as False so threads complete their work
        )
        threads.append(thread)
        thread.start()
        print(f"✅ Started Worker-{worker_id} ({voice})")
    
    print("✅ All threads started successfully!")
    
    # Wait a moment for all threads to load their models
    time.sleep(2)
    print("🚀 All models loaded - beginning parallel processing...")
    
    # Monitor progress and handle checkpointing
    completed_items = []
    failed_items = []
    all_timing_data = []
    active_threads = N_WORKERS
    last_checkpoint_index = start_index - 1
    
    start_time = time.time()
    
    while active_threads > 0:
        try:
            # Get result from any thread
            result = results_queue.get(timeout=1)
            
            if result["type"] == "success":
                completed_items.append(result)
                all_timing_data.append({
                    "global_idx": result["global_idx"],
                    "inference_time": result["inference_time"],
                    "worker_id": result["worker_id"]
                })
                
                # Check if we need to create a checkpoint (only on successful items)
                if len(completed_items) % CHECKPOINT_INTERVAL == 0:
                    # Get the highest successfully completed index
                    successful_indices = [item["global_idx"] for item in completed_items]
                    current_max_idx = max(successful_indices) if successful_indices else 0
                    
                    # Create JSON results for checkpoint
                    checkpoint_results = []
                    for item in completed_items[-CHECKPOINT_INTERVAL:]:  # Last CHECKPOINT_INTERVAL successful items
                        checkpoint_results.append({
                            'sample_id': item["global_idx"],
                            'processing_time': item["inference_time"],
                            'timestamp': time.time(),
                            'model_name': MODEL_ID,
                            'status': 'completed',
                            'worker_id': item["worker_id"],
                            'audio_path': item.get("audio_path", "")
                        })
                    
                    # Save JSON results without duplicates
                    save_json_results(checkpoint_results)
                    
                    # Save checkpoint with VERIFIED successful index
                    checkpoint_manager.save_checkpoint(
                        current_index=current_max_idx,
                        total_samples=total_items,
                        processed_samples=len(completed_items),
                        results_df=pd.DataFrame()  # Empty DataFrame since we use JSON
                    )
                    last_checkpoint_index = current_max_idx
                    print(f"💾 Checkpoint saved at successful index {current_max_idx}")
                
                print(f"📈 Progress: {len(completed_items)}/{items_added} successful "
                      f"({len(completed_items)/items_added*100:.1f}%)")
                
            elif result["type"] == "failure":
                failed_items.append(result)
                print(f"❌ Failed item {result['global_idx']}: {result['error']}")
                
            elif result["type"] == "finished":
                active_threads -= 1
                print(f"🏁 Thread {result['worker_id']} finished "
                      f"(processed {result['processed_count']} items, {result['successful_count']} successful)")
                all_timing_data.extend(result["timing_data"])
            
            results_queue.task_done()
            
        except queue.Empty:
            continue
    
    # All threads have finished - send sentinel values to stop any remaining threads
    print("⏹️  Sending stop signals to any remaining worker threads...")
    for _ in range(N_WORKERS):
        try:
            work_queue.put(None, timeout=1)  # Sentinel value to stop threads
        except:
            pass  # Queue might be full or threads already stopped
    
    # Wait for all threads to complete
    for thread in threads:
        thread.join(timeout=5)  # Wait up to 5 seconds per thread
    
    print("✅ All worker threads stopped successfully!")
    
    # Final checkpoint
    if completed_items:
        # Get highest successful index from completed items
        successful_indices = [item["global_idx"] for item in completed_items]
        final_max_idx = max(successful_indices) if successful_indices else 0
        
        # Create final JSON results
        final_checkpoint_results = []
        for item in completed_items:
            final_checkpoint_results.append({
                'sample_id': item["global_idx"],
                'processing_time': item["inference_time"],
                'timestamp': time.time(),
                'model_name': MODEL_ID,
                'status': 'completed',
                'worker_id': item["worker_id"],
                'audio_path': item.get("audio_path", "")
            })
        
        # Save failed items to results as well
        for item in failed_items:
            final_checkpoint_results.append({
                'sample_id': item["global_idx"],
                'timestamp': time.time(),
                'model_name': MODEL_ID,
                'status': 'failed',
                'error_message': item["error"],
                'worker_id': item["worker_id"]
            })
        
        # Save JSON results without duplicates
        save_json_results(final_checkpoint_results)
        
        # Save final checkpoint with successful index only
        checkpoint_manager.save_checkpoint(
            current_index=final_max_idx,
            total_samples=total_items,
            processed_samples=len(completed_items),
            results_df=pd.DataFrame()  # Empty DataFrame since we use JSON
        )
        print(f"💾 Final checkpoint saved at successful index {final_max_idx}")
    
    # Calculate and display statistics
    total_time = time.time() - start_time
    
    if all_timing_data:
        inference_times = [item["inference_time"] for item in all_timing_data]
        avg_inference_time = sum(inference_times) / len(inference_times)
        min_time = min(inference_times)
        max_time = max(inference_times)
        
        print("\n" + "="*60)
        print("📊 EXECUTION SUMMARY")
        print("="*60)
        print(f"✅ Items processed successfully: {len(completed_items)}")
        print(f"❌ Items failed: {len(failed_items)}")
        print(f"⏱️  Total time: {total_time:.2f}s ({total_time/60:.1f} min)")
        print(f"🔬 Average inference time: {avg_inference_time:.3f}s")
        print(f"⚡ Min inference time: {min_time:.3f}s")
        print(f"🐌 Max inference time: {max_time:.3f}s")
        print(f"🚀 Throughput: {len(completed_items)/total_time:.2f} items/sec")
        
        # Per-worker statistics
        worker_stats = {}
        for item in all_timing_data:
            worker_id = item["worker_id"]
            if worker_id not in worker_stats:
                worker_stats[worker_id] = []
            worker_stats[worker_id].append(item["inference_time"])
        
        print(f"\n👥 PER-WORKER STATISTICS:")
        for worker_id in sorted(worker_stats.keys()):
            times = worker_stats[worker_id]
            avg = sum(times) / len(times)
            voice = VOICES[worker_id - 1]
            print(f"  Worker {worker_id} ({voice}): {len(times)} items, "
                  f"avg {avg:.3f}s, min {min(times):.3f}s, max {max(times):.3f}s")
    
    print(f"\n🎉 All done! Checkpoint saved to {CHECKPOINT_DIR}")
    print(f"📄 Results saved to {RESULTS_FILE}")
    return completed_items, all_timing_data


def run_model(dataset_df: pd.DataFrame, worker_id: int, voice: str, work_queue: queue.Queue, 
             results_queue: queue.Queue, checkpoint_manager: CheckpointManager, total_items: int):
    """
    Worker function that runs as a thread.
    Each thread loads its own model instance and processes items from the queue.
    """
    print(f"[Worker-{worker_id}|{voice}] Loading model...")
    model = KittenTTS(MODEL_ID, backend="cuda")
    print(f"[Worker-{worker_id}|{voice}] Ready - waiting for work")
    
    processed_count = 0
    successful_count = 0
    timing_data = []
    
    while True:
        try:
            # Get work item from queue
            work_item = work_queue.get(timeout=2)
            
            if work_item is None:  # Sentinel value to stop thread
                work_queue.task_done()
                break
            
            # Skip if already completed (checkpoint recovery)
            checkpoint_data, _ = checkpoint_manager.load_checkpoint()
            if checkpoint_data and work_item.global_idx <= checkpoint_data.get("current_index", 0):
                work_queue.task_done()
                continue
            
            processed_count += 1
            
            try:
                # Process the item
                start_time = time.perf_counter()
                audio = model.generate(work_item.text, voice=voice)
                inference_time = time.perf_counter() - start_time
                
                # Save audio file
                os.makedirs(os.path.dirname(work_item.out_path), exist_ok=True)
                sf.write(work_item.out_path, audio, SAMPLE_RATE)
                
                # Record timing data
                timing_record = {
                    "worker_id": worker_id,
                    "voice": voice,
                    "global_idx": work_item.global_idx,
                    "inference_time": inference_time,
                    "timestamp": time.time()
                }
                timing_data.append(timing_record)
                
                # Send SUCCESS result to main thread
                results_queue.put({
                    "type": "success",
                    "worker_id": worker_id,
                    "global_idx": work_item.global_idx,
                    "inference_time": inference_time,
                    "text": work_item.text[:50] + "...",
                    "audio_path": work_item.out_path
                })
                
                successful_count += 1
                print(f"[Worker-{worker_id}|{voice}] ✅ SUCCESS {work_item.global_idx}/{total_items} "
                      f"in {inference_time:.3f}s")
                
            except Exception as processing_error:
                # Send FAILURE result to main thread
                results_queue.put({
                    "type": "failure",
                    "worker_id": worker_id,
                    "global_idx": work_item.global_idx,
                    "error": str(processing_error),
                    "text": work_item.text[:50] + "..."
                })
                print(f"[Worker-{worker_id}|{voice}] ❌ FAILED {work_item.global_idx}: {processing_error}")
            
            # Clean up resources after each item
            try:
                if 'audio' in locals():
                    del audio  # Delete audio tensor immediately
                if 'work_item' in locals():
                    del work_item  # Delete work item
                gc.collect()  # Force garbage collection
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()  # Clear CUDA cache
                    torch.cuda.synchronize()  # Sync CUDA operations
            except Exception as cleanup_error:
                print(f"[Worker-{worker_id}|{voice}] Cleanup warning: {cleanup_error}")
            
            work_queue.task_done()
            
        except queue.Empty:
            # Queue is empty but threads are still active - continue waiting
            continue
        except Exception as e:
            print(f"[Worker-{worker_id}|{voice}] Thread error: {e}")
            work_queue.task_done()
    
    # Send final results
    results_queue.put({
        "type": "finished",
        "worker_id": worker_id,
        "processed_count": processed_count,
        "successful_count": successful_count,
        "timing_data": timing_data
    })
    
    # Clean up model and resources when thread finishes
    try:
        del model  # Delete model instance
        gc.collect()  # Force garbage collection
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # Clear CUDA cache
            torch.cuda.synchronize()  # Sync CUDA operations
        print(f"[Worker-{worker_id}|{voice}] Resources cleaned up successfully")
    except Exception as cleanup_error:
        print(f"[Worker-{worker_id}|{voice}] Final cleanup error: {cleanup_error}")
    
    print(f"[Worker-{worker_id}|{voice}] Finished - processed {processed_count} items, {successful_count} successful")


def prepare_dataset():
    """Load and prepare the dataset."""
    print("📚 Loading datasets...")
    
    def load_with_split_tag(split_name):
        ds = load_dataset("dair-ai/emotion", split=split_name)
        df = ds.to_pandas()
        df["split"] = split_name
        return df

    train_df = load_with_split_tag("train")        # 16,000
    val_df   = load_with_split_tag("validation")   #  2,000
    test_df  = load_with_split_tag("test")         #  2,000

    merged_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    print(f"  Merged → {len(merged_df):,} rows")
    print(f"  (train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,})")
    
    return merged_df


if __name__ == "__main__":
    # Create output directory
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    random.seed(RANDOM_SEED)
    
    # Load dataset
    dataset = prepare_dataset()
    
    # Run the model with threading and checkpointing in a separate thread
    print("🚀 Starting KittenTTS processing thread...")
    processing_thread = threading.Thread(
        target=run_benchmark,
        args=(dataset,),
        name="KittenTTS-Processor",
        daemon=False
    )
    processing_thread.start()
    
    # Wait for the processing thread to complete
    processing_thread.join()
    
    print("✅ Processing completed!")