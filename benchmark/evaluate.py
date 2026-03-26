import json
import pandas as pd
import os
from datetime import datetime
from collections import defaultdict, Counter

class BenchmarkEvaluator:
    def __init__(self, data_dir="/home/manoj/Documents/Kitten-TTS/KittenTTS/benchmark/data"):
        self.data_dir = data_dir
        self.results_file = os.path.join(data_dir, "benchmark_results.parquet")
        self.json_output = os.path.join(data_dir, "benchmark_evaluation.json")
        
    def load_results(self):
        """Load benchmark results from parquet"""
        try:
            df = pd.read_parquet(self.results_file)
            print(f"✅ Loaded {len(df)} benchmark results")
            return df
        except FileNotFoundError:
            print("❌ No benchmark results found. Run the benchmark first!")
            return None
    
    def evaluate_performance(self, df):
        """Evaluate performance metrics"""
        success_df = df[df['status'] == 'success'].copy()
        
        evaluation = {
            "overview": {
                "total_samples": len(df),
                "successful_samples": len(success_df),
                "failed_samples": len(df) - len(success_df),
                "success_rate": round(len(success_df) / len(df) * 100, 2),
                "evaluation_timestamp": datetime.now().isoformat()
            },
            "performance_metrics": {
                "processing_time": {
                    "mean_seconds": round(success_df['processing_time'].mean(), 4),
                    "median_seconds": round(success_df['processing_time'].median(), 4),
                    "min_seconds": round(success_df['processing_time'].min(), 4),
                    "max_seconds": round(success_df['processing_time'].max(), 4),
                    "std_deviation": round(success_df['processing_time'].std(), 4),
                    "total_processing_time_seconds": round(success_df['processing_time'].sum(), 2)
                }
            },
            "dataset_splits": {},
            "emotion_analysis": {},
            "voice_analysis": {},
            "error_analysis": {},
            "quality_metrics": {}
        }
        
        # Analyze by dataset splits
        for split in df['split'].unique():
            split_data = df[df['split'] == split]
            split_success = split_data[split_data['status'] == 'success']
            
            evaluation["dataset_splits"][split] = {
                "total_samples": len(split_data),
                "successful_samples": len(split_success),
                "success_rate": round(len(split_success) / len(split_data) * 100, 2) if len(split_data) > 0 else 0,
                "avg_processing_time": round(split_success['processing_time'].mean(), 4) if len(split_success) > 0 else 0,
                "emotions_distribution": dict(Counter(split_data['emotion']))
            }
        
        # Analyze by emotions
        for emotion in df['emotion'].unique():
            emotion_data = df[df['emotion'] == emotion]
            emotion_success = emotion_data[emotion_data['status'] == 'success']
            
            evaluation["emotion_analysis"][emotion] = {
                "total_samples": len(emotion_data),
                "successful_samples": len(emotion_success),
                "success_rate": round(len(emotion_success) / len(emotion_data) * 100, 2) if len(emotion_data) > 0 else 0,
                "avg_processing_time": round(emotion_success['processing_time'].mean(), 4) if len(emotion_success) > 0 else 0,
                "min_processing_time": round(emotion_success['processing_time'].min(), 4) if len(emotion_success) > 0 else 0,
                "max_processing_time": round(emotion_success['processing_time'].max(), 4) if len(emotion_success) > 0 else 0
            }
        
        # Analyze by voice
        for voice in df['voice'].unique():
            voice_data = df[df['voice'] == voice]
            voice_success = voice_data[voice_data['status'] == 'success']
            
            evaluation["voice_analysis"][voice] = {
                "total_samples": len(voice_data),
                "successful_samples": len(voice_success),
                "success_rate": round(len(voice_success) / len(voice_data) * 100, 2) if len(voice_data) > 0 else 0,
                "avg_processing_time": round(voice_success['processing_time'].mean(), 4) if len(voice_success) > 0 else 0
            }
        
        # Error analysis
        failed_df = df[df['status'] == 'error']
        if len(failed_df) > 0:
            error_types = defaultdict(int)
            for error in failed_df['error_message']:
                if error:
                    error_types[str(error)] += 1
            
            evaluation["error_analysis"] = {
                "total_errors": len(failed_df),
                "error_rate_percentage": round(len(failed_df) / len(df) * 100, 2),
                "error_types": dict(error_types),
                "errors_by_split": dict(Counter(failed_df['split'])),
                "errors_by_emotion": dict(Counter(failed_df['emotion']))
            }
        
        # Quality metrics
        if len(success_df) > 0:
            evaluation["quality_metrics"] = {
                "processing_consistency": {
                    "coefficient_of_variation": round(success_df['processing_time'].std() / success_df['processing_time'].mean(), 4),
                    "percentile_95": round(success_df['processing_time'].quantile(0.95), 4),
                    "percentile_5": round(success_df['processing_time'].quantile(0.05), 4)
                },
                "text_length_analysis": {
                    "avg_text_length": round(success_df['text'].str.len().mean(), 2),
                    "max_text_length": int(success_df['text'].str.len().max()),
                    "min_text_length": int(success_df['text'].str.len().min()),
                    "text_time_correlation": round(success_df['text'].str.len().corr(success_df['processing_time']), 4)
                }
            }
        
        return evaluation
    
    def save_evaluation_json(self, evaluation):
        """Save evaluation to JSON file"""
        with open(self.json_output, 'w') as f:
            json.dump(evaluation, f, indent=2)
        print(f"✅ Evaluation saved to: {self.json_output}")
    
    def print_summary(self, evaluation):
        """Print evaluation summary"""
        print(f"\n{'='*60}")
        print(f"BENCHMARK EVALUATION SUMMARY")
        print(f"{'='*60}")
        
        overview = evaluation["overview"]
        print(f"Total Samples: {overview['total_samples']:,}")
        print(f"Successful: {overview['successful_samples']:,}")
        print(f"Failed: {overview['failed_samples']:,}")
        print(f"Success Rate: {overview['success_rate']}%")
        
        metrics = evaluation["performance_metrics"]["processing_time"]
        print(f"\n⏱️  Performance Metrics:")
        print(f"   Mean Time: {metrics['mean_seconds']}s")
        print(f"   Median Time: {metrics['median_seconds']}s")
        print(f"   Fastest: {metrics['min_seconds']}s")
        print(f"   Slowest: {metrics['max_seconds']}s")
        print(f"   Total Time: {metrics['total_processing_time_seconds']}s")
        
        print(f"\n📊 Dataset Splits:")
        for split, data in evaluation["dataset_splits"].items():
            print(f"   {split}: {data['total_samples']} samples ({data['success_rate']}% success)")
        
        print(f"\n😊 Emotion Performance:")
        for emotion, data in evaluation["emotion_analysis"].items():
            print(f"   {emotion}: {data['avg_processing_time']}s avg ({data['success_rate']}% success)")
        
        if evaluation["error_analysis"]:
            print(f"\n❌ Error Analysis:")
            errors = evaluation["error_analysis"]
            print(f"   Total Errors: {errors['total_errors']} ({errors['error_rate_percentage']}%)")
            print(f"   Main Error Types: {list(errors['error_types'].keys())[:3]}")
        
        print(f"{'='*60}")
    
    def run_evaluation(self):
        """Run complete evaluation"""
        print("🔍 Starting benchmark evaluation...")
        
        # Load results
        df = self.load_results()
        if df is None:
            return
        
        # Evaluate
        evaluation = self.evaluate_performance(df)
        
        # Save to JSON
        self.save_evaluation_json(evaluation)
        
        # Print summary
        self.print_summary(evaluation)
        
        return evaluation

# Additional utility functions for JSON analysis
def load_evaluation_json(json_path="/home/manoj/Documents/Kitten-TTS/KittenTTS/benchmark/data/benchmark_evaluation.json"):
    """Load evaluation from JSON file"""
    try:
        with open(json_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print("❌ No evaluation JSON found. Run evaluation first!")
        return None

def compare_evaluations(json1_path, json2_path):
    """Compare two evaluation JSON files"""
    eval1 = load_evaluation_json(json1_path)
    eval2 = load_evaluation_json(json2_path)
    
    if not eval1 or not eval2:
        return None
    
    comparison = {
        "comparison_timestamp": datetime.now().isoformat(),
        "file1": os.path.basename(json1_path),
        "file2": os.path.basename(json2_path),
        "performance_comparison": {
            "success_rate_change": eval2["overview"]["success_rate"] - eval1["overview"]["success_rate"],
            "avg_time_change": eval2["performance_metrics"]["processing_time"]["mean_seconds"] - eval1["performance_metrics"]["processing_time"]["mean_seconds"],
            "total_samples_change": eval2["overview"]["total_samples"] - eval1["overview"]["total_samples"]
        }
    }
    
    return comparison

if __name__ == "__main__":
    evaluator = BenchmarkEvaluator()
    evaluation = evaluator.run_evaluation()
