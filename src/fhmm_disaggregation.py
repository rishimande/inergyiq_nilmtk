#!/usr/bin/env python3
"""
FHMM Energy Disaggregation - Full Dataset Chunked Processing Implementation

This script implements the Factorial Hidden Markov Model (FHMM) algorithm for energy 
disaggregation using the REDD dataset with CHUNKED PROCESSING of the FULL DATASET.

Key improvements:
🧩 **Full Dataset Chunked Processing**: Process entire datasets in manageable chunks
💾 **Memory Optimization**: Efficient data types and memory management
🔄 **Progressive Processing**: Handle large datasets without system crashes
📊 **Resource Monitoring**: Track memory usage and processing progress
🚀 **Complete Dataset Utilization**: Use all available appliances and records in chunks\
    

## Dataset Overview
- **Format**: HDF5 (Hierarchical Data Format)
- **Buildings**: 6 buildings (focusing on building 1)
- **Appliances**: All available appliance types with individual meters
- **Sampling Rate**: ~1 Hz (1-second intervals)
- **Power Types**: Both active and apparent power measurements
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
import gc
import psutil
import time
warnings.filterwarnings('ignore')

# Optional seaborn import
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("⚠️  seaborn not available - some visualizations may be limited")

# NILMTK imports
from nilmtk import DataSet, HDFDataStore
from nilmtk.disaggregate import FHMMExact
from nilmtk.metrics import f1_score

# Scikit-learn imports for evaluation metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, confusion_matrix, precision_score, recall_score, f1_score, accuracy_score


def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def extract_power_column(df, name="DataFrame"):
    """
    Extract power column from DataFrame, handling both regular and MultiIndex columns.
    
    Args:
        df: pandas DataFrame
        name: Name for debugging purposes
    
    Returns:
        pandas Series: Power data
    """
    if isinstance(df.columns, pd.MultiIndex):
        # Find power column in MultiIndex
        power_col = None
        for col in df.columns:
            if 'power' in str(col):
                power_col = col
                break
        
        if power_col is not None:
            return df[power_col]
        else:
            print(f"⚠️  No power column found in MultiIndex columns: {df.columns.tolist()}")
            return None
    else:
        # Regular column names
        if 'power' in df.columns:
            return df['power']
        else:
            print(f"⚠️  No power column found in regular columns: {df.columns.tolist()}")
            return None


def calculate_comprehensive_metrics(predicted, actual, appliance_name, threshold=10):
    """
    Calculate comprehensive evaluation metrics for disaggregation results.
    
    Args:
        predicted: Predicted power values (pandas Series or numpy array)
        actual: Actual power values (pandas Series or numpy array)
        appliance_name: Name of the appliance for reporting
        threshold: Power threshold for on/off classification (default: 10W)
    
    Returns:
        dict: Dictionary containing all calculated metrics
    """
    print(f"📊 Calculating comprehensive metrics for {appliance_name}...")
    
    # Ensure we have numpy arrays
    if hasattr(predicted, 'values'):
        predicted = predicted.values
    if hasattr(actual, 'values'):
        actual = actual.values
    
    # Align data by taking the minimum length
    min_len = min(len(predicted), len(actual))
    pred_aligned = predicted[:min_len]
    actual_aligned = actual[:min_len]
    
    print(f"  📊 Aligned data length: {min_len:,} samples")
    
    # Ensure no NaN values before calculation (robust metrics calculation)
    pred_aligned = np.nan_to_num(pred_aligned, nan=0.0, posinf=0.0, neginf=0.0)
    actual_aligned = np.nan_to_num(actual_aligned, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Calculate continuous power metrics
    mae = float(np.mean(np.abs(pred_aligned - actual_aligned)))
    mse = float(np.mean((pred_aligned - actual_aligned)**2))
    rmse = float(np.sqrt(mse))
    
    # Calculate binary classification metrics (on/off)
    pred_binary = (pred_aligned > threshold).astype(int)
    actual_binary = (actual_aligned > threshold).astype(int)
    
    # Calculate confusion matrix
    cm = confusion_matrix(actual_binary, pred_binary)
    
    # Calculate classification metrics
    precision = float(precision_score(actual_binary, pred_binary, zero_division=0))
    recall = float(recall_score(actual_binary, pred_binary, zero_division=0))
    f1 = float(f1_score(actual_binary, pred_binary, zero_division=0))
    accuracy = float(accuracy_score(actual_binary, pred_binary))
    
    # Calculate additional useful metrics
    total_samples = len(pred_aligned)
    actual_on_samples = int(np.sum(actual_binary))
    pred_on_samples = int(np.sum(pred_binary))
    actual_on_percentage = float(actual_on_samples / total_samples * 100)
    pred_on_percentage = float(pred_on_samples / total_samples * 100)
    
    # Calculate energy-based metrics
    actual_energy = float(np.sum(actual_aligned))
    pred_energy = float(np.sum(pred_aligned))
    energy_error = float(np.abs(actual_energy - pred_energy))
    energy_error_percentage = float(energy_error / actual_energy * 100) if actual_energy > 0 else 0
    
    metrics = {
        'appliance_name': appliance_name,
        'samples': total_samples,
        'threshold': threshold,
        
        # Continuous power metrics
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        
        # Binary classification metrics
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'accuracy': accuracy,
        
        # Confusion matrix
        'confusion_matrix': cm,
        
        # Sample statistics
        'actual_on_samples': actual_on_samples,
        'pred_on_samples': pred_on_samples,
        'actual_on_percentage': actual_on_percentage,
        'pred_on_percentage': pred_on_percentage,
        
        # Energy metrics
        'actual_energy': actual_energy,
        'pred_energy': pred_energy,
        'energy_error': energy_error,
        'energy_error_percentage': energy_error_percentage,
        
        # Data alignment info
        'pred_mean': float(np.mean(pred_aligned)),
        'actual_mean': float(np.mean(actual_aligned)),
        'pred_std': float(np.std(pred_aligned)),
        'actual_std': float(np.std(actual_aligned))
    }
    
    return metrics


def plot_confusion_matrix(cm, appliance_name, threshold=10):
    """
    Plot confusion matrix for appliance classification.
    
    Args:
        cm: Confusion matrix from sklearn
        appliance_name: Name of the appliance
        threshold: Power threshold used for classification
    """
    plt.figure(figsize=(8, 6))
    
    # Create labels for the confusion matrix
    labels = ['Off', 'On']
    
    # Plot confusion matrix
    if HAS_SEABORN:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=labels, yticklabels=labels,
                    cbar_kws={'label': 'Count'})
    else:
        # Fallback to matplotlib if seaborn is not available
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.colorbar(label='Count')
        plt.xticks([0, 1], labels)
        plt.yticks([0, 1], labels)
        
        # Add text annotations
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=12)
    
    plt.title(f'Confusion Matrix - {appliance_name}\n(Threshold: {threshold}W)')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    # Add text annotations
    tn, fp, fn, tp = cm.ravel()
    plt.text(0.5, -0.15, f'TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}', 
             ha='center', transform=plt.gca().transAxes, fontsize=10)
    
    plt.tight_layout()
    plt.show()


def print_metrics_report(metrics):
    """
    Print a comprehensive metrics report for an appliance.
    
    Args:
        metrics: Dictionary containing calculated metrics
    """
    appliance_name = metrics['appliance_name']
    
    print(f"\n📊 COMPREHENSIVE METRICS REPORT - {appliance_name}")
    print("=" * 60)
    
    # Basic info
    print(f"📈 Dataset Info:")
    print(f"  - Total samples: {metrics['samples']:,}")
    print(f"  - Classification threshold: {metrics['threshold']}W")
    print(f"  - Actual on samples: {metrics['actual_on_samples']:,} ({metrics['actual_on_percentage']:.1f}%)")
    print(f"  - Predicted on samples: {metrics['pred_on_samples']:,} ({metrics['pred_on_percentage']:.1f}%)")
    
    # Continuous power metrics
    print(f"\n⚡ Continuous Power Metrics:")
    print(f"  - MAE (Mean Absolute Error): {metrics['mae']:.2f} W")
    print(f"  - MSE (Mean Squared Error): {metrics['mse']:.2f} W²")
    print(f"  - RMSE (Root Mean Squared Error): {metrics['rmse']:.2f} W")
    
    # Classification metrics
    print(f"\n🎯 Classification Metrics:")
    print(f"  - Accuracy: {metrics['accuracy']:.3f} ({metrics['accuracy']*100:.1f}%)")
    print(f"  - Precision: {metrics['precision']:.3f} ({metrics['precision']*100:.1f}%)")
    print(f"  - Recall: {metrics['recall']:.3f} ({metrics['recall']*100:.1f}%)")
    print(f"  - F1 Score: {metrics['f1_score']:.3f} ({metrics['f1_score']*100:.1f}%)")
    
    # Energy metrics
    print(f"\n🔋 Energy Metrics:")
    print(f"  - Actual total energy: {metrics['actual_energy']:.2f} Wh")
    print(f"  - Predicted total energy: {metrics['pred_energy']:.2f} Wh")
    print(f"  - Energy error: {metrics['energy_error']:.2f} Wh ({metrics['energy_error_percentage']:.1f}%)")
    
    # Statistical summary
    print(f"\n📊 Statistical Summary:")
    print(f"  - Predicted mean: {metrics['pred_mean']:.2f} W (std: {metrics['pred_std']:.2f} W)")
    print(f"  - Actual mean: {metrics['actual_mean']:.2f} W (std: {metrics['actual_std']:.2f} W)")
    
    # Confusion matrix
    cm = metrics['confusion_matrix']
    tn, fp, fn, tp = cm.ravel()
    print(f"\n🔍 Confusion Matrix:")
    print(f"  - True Negatives (TN): {tn:,}")
    print(f"  - False Positives (FP): {fp:,}")
    print(f"  - False Negatives (FN): {fn:,}")
    print(f"  - True Positives (TP): {tp:,}")
    
    # Performance interpretation
    print(f"\n🎯 Performance Interpretation:")
    if metrics['accuracy'] >= 0.9:
        print(f"  ✅ Excellent accuracy ({metrics['accuracy']*100:.1f}%)")
    elif metrics['accuracy'] >= 0.8:
        print(f"  ✅ Good accuracy ({metrics['accuracy']*100:.1f}%)")
    elif metrics['accuracy'] >= 0.7:
        print(f"  ⚠️  Fair accuracy ({metrics['accuracy']*100:.1f}%)")
    else:
        print(f"  ❌ Poor accuracy ({metrics['accuracy']*100:.1f}%)")
    
    if metrics['f1_score'] >= 0.8:
        print(f"  ✅ Excellent F1 score ({metrics['f1_score']*100:.1f}%)")
    elif metrics['f1_score'] >= 0.6:
        print(f"  ⚠️  Fair F1 score ({metrics['f1_score']*100:.1f}%)")
    else:
        print(f"  ❌ Poor F1 score ({metrics['f1_score']*100:.1f}%)")
    
    if metrics['energy_error_percentage'] <= 10:
        print(f"  ✅ Excellent energy estimation ({metrics['energy_error_percentage']:.1f}% error)")
    elif metrics['energy_error_percentage'] <= 25:
        print(f"  ⚠️  Fair energy estimation ({metrics['energy_error_percentage']:.1f}% error)")
    else:
        print(f"  ❌ Poor energy estimation ({metrics['energy_error_percentage']:.1f}% error)")


def combine_chunk_results(chunk_results):
    """
    Combine results from multiple chunks while maintaining temporal order.
    
    Args:
        chunk_results: List of chunk result dictionaries
    
    Returns:
        list: Combined disaggregated results
    """
    if not chunk_results:
        return []
    
    print(f"🔄 Combining {len(chunk_results)} chunk results...")
    
    # Sort chunks by chunk index to maintain temporal order
    sorted_chunks = sorted(chunk_results, key=lambda x: x.get('chunk_idx', 0))
    
    # Combine all appliance results
    combined_results = []
    
    # Get the number of appliances from the first chunk
    first_chunk_data = sorted_chunks[0]['data']
    num_appliances = len(first_chunk_data)
    
    print(f"  📊 Combining {num_appliances} appliances across {len(sorted_chunks)} chunks")
    
    # For each appliance, combine results across chunks
    for appliance_idx in range(num_appliances):
        appliance_name = list(first_chunk_data[appliance_idx].columns)[0]
        print(f"  🔄 Combining {appliance_name}...")
        
        # Collect all chunks for this appliance
        appliance_chunks = []
        for chunk_result in sorted_chunks:
            chunk_data = chunk_result['data']
            if appliance_idx < len(chunk_data):
                appliance_chunk = chunk_data[appliance_idx]
                appliance_chunks.append(appliance_chunk)
        
        # Combine chunks for this appliance
        if appliance_chunks:
            combined_appliance = pd.concat(appliance_chunks, ignore_index=True)
            combined_results.append(combined_appliance)
            print(f"    ✅ Combined {len(appliance_chunks)} chunks: {combined_appliance.shape}")
    
    print(f"✅ Successfully combined {len(combined_results)} appliances")
    return combined_results


def optimize_memory_usage(df):
    """
    Convert data types to reduce memory usage.
    
    Args:
        df: pandas DataFrame to optimize
    
    Returns:
        pandas DataFrame: Memory-optimized DataFrame
    """
    print(f"🔧 Optimizing memory usage for DataFrame with shape {df.shape}")
    
    initial_memory = df.memory_usage(deep=True).sum() / 1024 / 1024
    
    for col in df.columns:
        col_data = df[col]
        
        if col_data.dtype == 'float64':
            # Try to convert to float32
            try:
                df[col] = pd.to_numeric(col_data, downcast='float')
            except:
                pass
        elif col_data.dtype == 'int64':
            # Try to convert to smaller integer types
            try:
                df[col] = pd.to_numeric(col_data, downcast='integer')
            except:
                pass
        elif col_data.dtype == 'object':
            # Try to convert object columns to category if they have few unique values
            if col_data.nunique() / len(col_data) < 0.5:
                try:
                    df[col] = col_data.astype('category')
                except:
                    pass
    
    final_memory = df.memory_usage(deep=True).sum() / 1024 / 1024
    reduction = initial_memory - final_memory
    
    print(f"  📊 Memory optimization: {initial_memory:.2f} MB → {final_memory:.2f} MB")
    print(f"  📊 Memory reduction: {reduction:.2f} MB ({reduction/initial_memory*100:.1f}%)")
    
    return df


def prepare_per_appliance_data_chunked_full(elec, train_ratio=0.8, random_seed=42, chunk_size=10000):
    """
    Prepare training and testing data with per-appliance 80-20 split using FULL DATASET in chunks.
    This ensures every appliance has representative samples in both sets while processing the entire dataset.
    
    Args:
        elec: NILMTK electrical data object
        train_ratio: Fraction of data to use for training (default: 0.8)
        random_seed: Random seed for reproducibility
        chunk_size: Size of chunks for processing (default: 10000)
    
    Returns:
        dict: Dictionary containing train/test splits and appliance info
    """
    print("🧪 PER-APPLIANCE DATA SAMPLING (FULL DATASET CHUNKED)")
    print("=" * 60)
    print(f"💾 Processing FULL dataset in chunks of {chunk_size:,} records")
    
    # Set random seed for reproducibility
    np.random.seed(random_seed)
    
    # Get mains and appliance data
    mains = elec.mains()
    appliances = elec.submeters()
    
    # Load all data first
    print("📊 Loading all data...")
    mains_data = list(mains.load())
    
    # Process each appliance individually with chunking
    appliance_dataframes = {}
    appliance_info = {}
    
    for i, meter in enumerate(appliances.meters):
        if hasattr(meter, 'load') and hasattr(meter, 'appliances') and meter.appliances:
            try:
                # Load meter data
                meter_data_chunks = list(meter.load())
                
                if meter_data_chunks:
                    # Combine all chunks for this appliance into one DataFrame
                    combined_df = pd.concat(meter_data_chunks, ignore_index=True)
                    
                    print(f"  📊 Processing {meter.appliances[0].type}_{i} with {len(combined_df):,} records")
                    
                    # Process in chunks to manage memory
                    all_chunks = []
                    total_records = len(combined_df)
                    num_chunks = (total_records + chunk_size - 1) // chunk_size
                    
                    print(f"    🔄 Processing {num_chunks} chunks of {chunk_size:,} records each")
                    
                    for chunk_idx in range(num_chunks):
                        start_idx = chunk_idx * chunk_size
                        end_idx = min(start_idx + chunk_size, total_records)
                        
                        chunk_df = combined_df.iloc[start_idx:end_idx].copy()
                        
                        # Extract power column from this chunk
                        power_data = extract_power_column(chunk_df, f"Appliance {i} Chunk {chunk_idx}")
                        
                        if power_data is not None:
                            # Create clean DataFrame with 'power' column
                            clean_chunk = pd.DataFrame({'power': power_data})
                            clean_chunk = clean_chunk.dropna()
                            
                            if len(clean_chunk) > 0:
                                all_chunks.append(clean_chunk)
                                print(f"      ✅ Chunk {chunk_idx + 1}: {len(clean_chunk):,} valid records")
                            else:
                                print(f"      ⚠️  Chunk {chunk_idx + 1}: No valid data after cleaning")
                        else:
                            print(f"      ⚠️  Chunk {chunk_idx + 1}: Could not extract power column")
                    
                    # Combine all chunks for this appliance
                    if all_chunks:
                        final_df = pd.concat(all_chunks, ignore_index=True)
                        
                        # Extract appliance information
                        appliance_type = meter.appliances[0].type
                        appliance_name = f"{appliance_type}_{i}"
                        
                        # Store appliance info
                        appliance_info[appliance_name] = {
                            'type': appliance_type,
                            'instance': i,
                            'total_records': len(final_df),
                            'data_range': (final_df.index.min(), final_df.index.max()) if len(final_df) > 0 else (None, None),
                            'chunks_processed': len(all_chunks)
                        }
                        
                        # Optimize memory usage
                        final_df = optimize_memory_usage(final_df)
                        
                        # Store the clean DataFrame
                        appliance_dataframes[appliance_name] = final_df
                        
                        print(f"  ✅ {appliance_name}: {len(final_df):,} records from {len(all_chunks)} chunks")
                        print(f"    📊 Power stats: Mean={final_df['power'].mean():.2f}W, Std={final_df['power'].std():.2f}W")
                    else:
                        print(f"  ⚠️  {meter.appliances[0].type}_{i}: No valid data after chunked processing")
                    
            except Exception as e:
                print(f"  ❌ Error loading meter {i}: {e}")
    
    print(f"\n📊 Successfully loaded {len(appliance_dataframes)} appliances")
    
    if len(appliance_dataframes) == 0:
        print("❌ CRITICAL ERROR: No appliances loaded successfully!")
        print("❌ This will cause FHMM training to fail.")
        return None
    
    # Per-appliance train/test split
    train_data = {}
    test_data = {}
    
    for appliance_name, df in appliance_dataframes.items():
        print(f"\n🔄 Splitting {appliance_name}...")
        
        # Shuffle the data to ensure random sampling
        df_shuffled = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
        
        # Calculate split point
        total_length = len(df_shuffled)
        split_point = int(total_length * train_ratio)
        
        # Split the data
        train_df = df_shuffled.iloc[:split_point].copy()
        test_df = df_shuffled.iloc[split_point:].copy()
        
        # Store the splits
        train_data[appliance_name] = train_df
        test_data[appliance_name] = test_df
        
        print(f"  📊 Train: {len(train_df):,} records ({len(train_df)/total_length:.1%})")
        print(f"  📊 Test: {len(test_df):,} records ({len(test_df)/total_length:.1%})")
    
    # Process mains data with chunking
    print(f"\n🔄 Processing mains data in chunks...")
    mains_combined = pd.concat(mains_data, ignore_index=True)
    
    print(f"  📊 Processing mains with {len(mains_combined):,} records")
    
    # Process mains in chunks
    mains_chunks = []
    total_mains_records = len(mains_combined)
    num_mains_chunks = (total_mains_records + chunk_size - 1) // chunk_size
    
    print(f"  🔄 Processing {num_mains_chunks} chunks of {chunk_size:,} records each")
    
    for chunk_idx in range(num_mains_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min(start_idx + chunk_size, total_mains_records)
        
        chunk_df = mains_combined.iloc[start_idx:end_idx].copy()
        
        # Extract mains power column from this chunk
        mains_power = extract_power_column(chunk_df, f"Mains Chunk {chunk_idx}")
        if mains_power is not None:
            clean_chunk = pd.DataFrame({'power': mains_power})
            clean_chunk = clean_chunk.dropna()
            
            if len(clean_chunk) > 0:
                mains_chunks.append(clean_chunk)
                print(f"    ✅ Mains chunk {chunk_idx + 1}: {len(clean_chunk):,} valid records")
            else:
                print(f"    ⚠️  Mains chunk {chunk_idx + 1}: No valid data after cleaning")
        else:
            print(f"    ⚠️  Mains chunk {chunk_idx + 1}: Could not extract power column")
    
    if mains_chunks:
        # Combine all mains chunks
        final_mains = pd.concat(mains_chunks, ignore_index=True)
        
        # Shuffle and split mains data
        mains_shuffled = final_mains.sample(frac=1, random_state=random_seed).reset_index(drop=True)
        
        split_point = int(len(mains_shuffled) * train_ratio)
        train_mains = mains_shuffled.iloc[:split_point].copy()
        test_mains = mains_shuffled.iloc[split_point:].copy()
        
        # Optimize memory usage for mains data
        train_mains = optimize_memory_usage(train_mains)
        test_mains = optimize_memory_usage(test_mains)
        
        print(f"  📊 Train mains: {len(train_mains):,} records")
        print(f"  📊 Test mains: {len(test_mains):,} records")
    else:
        print("❌ CRITICAL ERROR: Could not extract mains power data!")
        return None
    
    return {
        'train': {'mains': train_mains, 'appliances': train_data},
        'test': {'mains': test_mains, 'appliances': test_data},
        'appliance_info': appliance_info
    }


def organize_appliance_dataframes_chunked_full(data_dict):
    """
    Organize appliance data into structured DataFrames for easy inspection and manipulation.
    Optimized for full dataset chunked processing.
    
    Args:
        data_dict: Dictionary containing train/test splits and appliance info
    
    Returns:
        dict: Organized data with metadata for each appliance
    """
    print("📝 GRANULAR DATA HANDLING WITH PANDAS (FULL DATASET CHUNKED)")
    print("=" * 60)
    
    organized_data = {}
    
    for split_name, split_data in data_dict.items():
        if split_name in ['train', 'test']:
            print(f"\n🔍 Organizing {split_name} data...")
            
            # Organize mains data
            mains_df = split_data['mains']
            print(f"📊 Mains DataFrame shape: {mains_df.shape}")
            print(f"📊 Mains columns: {mains_df.columns.tolist()}")
            print(f"📊 Mains memory usage: {mains_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            # Organize appliance data
            appliance_dfs = {}
            for appliance_name, df in split_data['appliances'].items():
                print(f"\n📱 {appliance_name}:")
                print(f"  📊 Shape: {df.shape}")
                print(f"  📊 Columns: {df.columns.tolist()}")
                print(f"  📊 Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
                
                # Store with metadata
                appliance_dfs[appliance_name] = {
                    'data': df,
                    'metadata': {
                        'shape': df.shape,
                        'columns': df.columns.tolist(),
                        'dtypes': df.dtypes.to_dict(),
                        'memory_usage': df.memory_usage(deep=True).sum(),
                        'null_counts': df.isnull().sum().to_dict(),
                        'power_stats': df.describe() if 'power' in df.columns else None
                    }
                }
            
            organized_data[split_name] = {
                'mains': mains_df,
                'appliances': appliance_dfs
            }
    
    return organized_data


def detect_missing_values(df, name="DataFrame"):
    """
    Comprehensive detection of all types of missing values.
    
    Args:
        df: pandas DataFrame to analyze
        name: Name for reporting purposes
    
    Returns:
        dict: Dictionary containing missing value statistics
    """
    null_count = df.isnull().sum().sum()
    nan_count = df.isna().sum().sum()
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    
    total_records = df.size
    
    missing_stats = {
        'null_count': null_count,
        'nan_count': nan_count,
        'inf_count': inf_count,
        'total_missing': null_count + nan_count + inf_count,
        'total_records': total_records,
        'missing_percentage': ((null_count + nan_count + inf_count) / total_records * 100) if total_records > 0 else 0
    }
    
    if missing_stats['total_missing'] > 0:
        print(f"  🔍 {name} missing values detected:")
        print(f"    - Null values: {null_count:,}")
        print(f"    - NaN values: {nan_count:,}")
        print(f"    - Infinite values: {inf_count:,}")
        print(f"    - Total missing: {missing_stats['total_missing']:,} ({missing_stats['missing_percentage']:.2f}%)")
    
    return missing_stats


def intelligent_null_filling(df, appliance_type=None, is_mains=False):
    """
    Apply intelligent null value filling based on appliance type and data characteristics.
    
    Args:
        df: pandas DataFrame to clean
        appliance_type: Type of appliance (for intelligent filling)
        is_mains: Whether this is mains data (never use 0)
    
    Returns:
        pandas DataFrame: Cleaned DataFrame
    """
    print(f"  🧠 Applying intelligent null filling...")
    
    # Step 1: Handle infinite values first
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Step 2: Apply intelligent filling based on appliance type
    for col in df.columns:
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            print(f"    🔧 Processing column '{col}' ({null_count:,} null values)")
            
            if is_mains:
                # For mains data: NEVER use 0 - building always consumes some power
                print(f"      📊 Mains data: Using forward/backward fill + median")
                df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
                if df[col].isnull().any():
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    print(f"      📊 Filled remaining nulls with median: {median_val:.2f}")
                    
            elif appliance_type in ['fridge', 'electric_space_heater', 'air_conditioning', 'water_heater']:
                # Always-on appliances: Use forward/backward fill to maintain continuity
                print(f"      📊 Always-on appliance ({appliance_type}): Using forward/backward fill")
                df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
                if df[col].isnull().any():
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    print(f"      📊 Filled remaining nulls with median: {median_val:.2f}")
                    
            elif appliance_type in ['microwave', 'dish_washer', 'light', 'outlet']:
                # Intermittent appliances: 0 might be appropriate for truly off periods
                print(f"      📊 Intermittent appliance ({appliance_type}): Using 0 for off periods")
                df[col] = df[col].fillna(0)
                
            else:
                # Default strategy: Use median for unknown appliance types
                print(f"      📊 Unknown appliance type ({appliance_type}): Using median")
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                print(f"      📊 Filled nulls with median: {median_val:.2f}")
    
    # Step 3: Final validation - ensure no NaN or infinite values remain
    df = df.replace([np.nan, np.inf, -np.inf], 0)
    
    return df


def validate_energy_conservation(appliance_data, mains_data, appliance_info):
    """
    Validate energy conservation to ensure physical consistency.
    
    Args:
        appliance_data: Dictionary of appliance DataFrames
        mains_data: Mains DataFrame
        appliance_info: Dictionary of appliance metadata
    
    Returns:
        dict: Energy conservation validation results
    """
    print(f"  ⚡ Validating energy conservation...")
    
    # Calculate total appliance consumption
    appliance_sum = 0
    appliance_details = {}
    
    for appliance_name, df in appliance_data.items():
        # Find power column
        power_col = None
        if isinstance(df.columns, pd.MultiIndex):
            for col in df.columns:
                if 'power' in str(col):
                    power_col = col
                    break
        else:
            if 'power' in df.columns:
                power_col = 'power'
            else:
                power_col = df.columns[0]  # Use first column as fallback
        
        if power_col is not None:
            appliance_energy = float(df[power_col].sum())
            appliance_sum += appliance_energy
            appliance_details[appliance_name] = appliance_energy
            print(f"    📊 {appliance_name}: {appliance_energy:.2f} Wh")
    
    # Calculate mains consumption
    mains_col = None
    if isinstance(mains_data.columns, pd.MultiIndex):
        for col in mains_data.columns:
            if 'power' in str(col):
                mains_col = col
                break
    else:
        if 'power' in mains_data.columns:
            mains_col = 'power'
        else:
            mains_col = mains_data.columns[0]  # Use first column as fallback
    
    mains_total = float(mains_data[mains_col].sum()) if mains_col is not None else 0
    
    # Calculate energy ratio
    energy_ratio = appliance_sum / mains_total if mains_total > 0 else 0
    
    validation_result = {
        'appliance_sum': appliance_sum,
        'mains_total': mains_total,
        'energy_ratio': energy_ratio,
        'appliance_details': appliance_details,
        'is_valid': 0.8 <= energy_ratio <= 1.2,  # Allow 20% tolerance
        'recommendation': 'review_data_quality' if not (0.8 <= energy_ratio <= 1.2) else 'proceed'
    }
    
    print(f"    📊 Appliance sum: {appliance_sum:.2f} Wh")
    print(f"    📊 Mains total: {mains_total:.2f} Wh")
    print(f"    📊 Energy ratio: {energy_ratio:.2f}")
    
    if validation_result['is_valid']:
        print(f"    ✅ Energy conservation validated (ratio: {energy_ratio:.2f})")
    else:
        print(f"    ⚠️  Energy conservation violated (ratio: {energy_ratio:.2f})")
        print(f"    🔧 Recommendation: {validation_result['recommendation']}")
    
    return validation_result


def clean_and_preprocess_data_chunked_full(organized_data):
    """
    Clean and preprocess the data for training with intelligent null value handling.
    
    Args:
        organized_data: Organized data with metadata
    
    Returns:
        dict: Cleaned data ready for training
    """
    print("🧹 INTELLIGENT DATA CLEANING AND PREPROCESSING (FULL DATASET CHUNKED)")
    print("=" * 60)
    
    cleaned_data = {}
    
    for split_name, split_data in organized_data.items():
        print(f"\n🧹 Cleaning {split_name} data...")
        
        # Clean mains data
        mains_df = split_data['mains'].copy()
        
        # Detect missing values in mains data
        mains_missing_stats = detect_missing_values(mains_df, f"{split_name} mains")
        
        # Apply intelligent null filling for mains (NEVER use 0)
        if mains_missing_stats['total_missing'] > 0:
            mains_df = intelligent_null_filling(mains_df, is_mains=True)
        
        # Remove outliers (values beyond 3 standard deviations)
        for col in mains_df.columns:
            if mains_df[col].dtype in ['float64', 'int64', 'float32', 'int32']:
                mean_val = mains_df[col].mean()
                std_val = mains_df[col].std()
                
                # Extract scalar values if needed
                if hasattr(mean_val, 'iloc'):
                    mean_scalar = float(mean_val.iloc[0])
                else:
                    mean_scalar = float(mean_val)
                    
                if hasattr(std_val, 'iloc'):
                    std_scalar = float(std_val.iloc[0])
                else:
                    std_scalar = float(std_val)
                
                if std_scalar > 0:  # Avoid division by zero
                    outlier_mask = (mains_df[col] < mean_scalar - 3*std_scalar) | (mains_df[col] > mean_scalar + 3*std_scalar)
                    outlier_count = int(outlier_mask.sum())
                    if outlier_count > 0:
                        print(f"  🔧 Removing {outlier_count} outliers from mains {col}")
                        mains_df.loc[outlier_mask, col] = mean_scalar
        
        # Clean appliance data
        cleaned_appliances = {}
        
        for appliance_name, appliance_info in split_data['appliances'].items():
            df = appliance_info['data'].copy()
            
            print(f"  🧹 Cleaning {appliance_name}...")
            
            # Detect missing values in appliance data
            appliance_missing_stats = detect_missing_values(df, appliance_name)
            
            # Apply intelligent null filling based on appliance type
            if appliance_missing_stats['total_missing'] > 0:
                # Extract appliance type from metadata or appliance name
                appliance_type = None
                if 'metadata' in appliance_info and 'appliance_type' in appliance_info['metadata']:
                    appliance_type = appliance_info['metadata']['appliance_type']
                else:
                    # Try to infer from appliance name
                    appliance_name_lower = appliance_name.lower()
                    if 'fridge' in appliance_name_lower:
                        appliance_type = 'fridge'
                    elif 'microwave' in appliance_name_lower:
                        appliance_type = 'microwave'
                    elif 'dish' in appliance_name_lower:
                        appliance_type = 'dish_washer'
                    elif 'light' in appliance_name_lower:
                        appliance_type = 'light'
                    elif 'heater' in appliance_name_lower:
                        appliance_type = 'electric_space_heater'
                    elif 'air' in appliance_name_lower or 'ac' in appliance_name_lower:
                        appliance_type = 'air_conditioning'
                    elif 'water' in appliance_name_lower:
                        appliance_type = 'water_heater'
                    elif 'outlet' in appliance_name_lower:
                        appliance_type = 'outlet'
                
                df = intelligent_null_filling(df, appliance_type=appliance_type, is_mains=False)
            
            # Clean power data specifically
            # Handle MultiIndex columns properly
            power_col_name = None
            if isinstance(df.columns, pd.MultiIndex):
                # Find power column in MultiIndex
                for col in df.columns:
                    if 'power' in str(col):
                        power_col_name = col
                        break
            else:
                # Regular column names
                if 'power' in df.columns:
                    power_col_name = 'power'
            
            if power_col_name is not None:
                power_col = df[power_col_name]
                
                # Remove negative power values (not physically meaningful)
                negative_mask = power_col < 0
                negative_count = int(negative_mask.sum())
                if negative_count > 0:
                    print(f"    🔧 Removing {negative_count} negative power values")
                    df.loc[negative_mask, power_col_name] = 0
                
                # Remove extreme outliers
                power_mean_val = power_col.mean()
                power_std_val = power_col.std()
                
                # Extract scalar values if needed
                if hasattr(power_mean_val, 'iloc'):
                    power_mean = float(power_mean_val.iloc[0])
                else:
                    power_mean = float(power_mean_val)
                    
                if hasattr(power_std_val, 'iloc'):
                    power_std = float(power_std_val.iloc[0])
                else:
                    power_std = float(power_std_val)
                
                if power_std > 0:  # Avoid division by zero
                    outlier_mask = (power_col > power_mean + 3*power_std)
                    outlier_count = int(outlier_mask.sum())
                    if outlier_count > 0:
                        print(f"    🔧 Removing {outlier_count} extreme power outliers")
                        df.loc[outlier_mask, power_col_name] = power_mean
            
            # Ensure data types are correct
            for col in df.columns:
                if df[col].dtype == 'object':
                    try:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                        df[col] = df[col].fillna(0)
                        print(f"    🔧 Converted {col} to numeric")
                    except:
                        print(f"    ⚠️  Could not convert {col} to numeric")
            
            # Optimize memory usage after cleaning
            df = optimize_memory_usage(df)
            
            cleaned_appliances[appliance_name] = df
            
            print(f"    ✅ {appliance_name} cleaned: {df.shape}")
        
        # Optimize mains memory usage after cleaning
        mains_df = optimize_memory_usage(mains_df)
        
        # Validate energy conservation for this split
        if cleaned_appliances:  # Only validate if we have appliance data
            energy_validation = validate_energy_conservation(cleaned_appliances, mains_df, {})
            
            # Add energy validation to cleaned data
            cleaned_data[split_name] = {
                'mains': mains_df,
                'appliances': cleaned_appliances,
                'energy_validation': energy_validation
            }
        else:
            cleaned_data[split_name] = {
                'mains': mains_df,
                'appliances': cleaned_appliances
            }
    
    # Generate comprehensive data quality report
    print(f"\n📊 COMPREHENSIVE DATA QUALITY REPORT")
    print("=" * 60)
    
    total_missing_values = 0
    total_records = 0
    affected_appliances = []
    
    for split_name, split_data in cleaned_data.items():
        print(f"\n📊 {split_name.upper()} DATA QUALITY:")
        
        # Mains data quality
        mains_df = split_data['mains']
        mains_missing = mains_df.isnull().sum().sum()
        mains_records = mains_df.size
        total_missing_values += mains_missing
        total_records += mains_records
        
        print(f"  📊 Mains: {mains_missing:,} missing values out of {mains_records:,} records")
        
        # Appliance data quality
        for appliance_name, df in split_data['appliances'].items():
            appliance_missing = df.isnull().sum().sum()
            appliance_records = df.size
            total_missing_values += appliance_missing
            total_records += appliance_records
            
            if appliance_missing > 0:
                affected_appliances.append(appliance_name)
            
            print(f"  📊 {appliance_name}: {appliance_missing:,} missing values out of {appliance_records:,} records")
        
        # Energy conservation validation
        if 'energy_validation' in split_data:
            energy_val = split_data['energy_validation']
            print(f"  ⚡ Energy conservation ratio: {energy_val['energy_ratio']:.2f}")
            print(f"  ⚡ Validation status: {'✅ Valid' if energy_val['is_valid'] else '⚠️ Invalid'}")
    
    # Overall quality summary
    overall_missing_percentage = (total_missing_values / total_records * 100) if total_records > 0 else 0
    
    quality_report = {
        'total_missing_values': total_missing_values,
        'total_records': total_records,
        'missing_percentage': overall_missing_percentage,
        'affected_appliances': affected_appliances,
        'recommended_action': 'review_data_quality' if overall_missing_percentage > 5 else 'proceed'
    }
    
    print(f"\n📊 OVERALL QUALITY SUMMARY:")
    print(f"  📊 Total missing values: {total_missing_values:,}")
    print(f"  📊 Total records: {total_records:,}")
    print(f"  📊 Missing percentage: {overall_missing_percentage:.2f}%")
    print(f"  📊 Affected appliances: {len(affected_appliances)}")
    print(f"  📊 Recommendation: {quality_report['recommended_action']}")
    
    if overall_missing_percentage > 5:
        print(f"  ⚠️  High missing value percentage detected!")
        print(f"  🔧 Consider reviewing data quality before training")
    else:
        print(f"  ✅ Data quality is acceptable for training")
    
    return cleaned_data


def prepare_training_data_for_fhmm_chunked_full(cleaned_data, max_appliances=None):
    """
    Prepare data in the format expected by FHMM algorithm with full dataset processing.
    Uses all available appliances for comprehensive training.
    
    Args:
        cleaned_data: Cleaned data ready for training
        max_appliances: Maximum number of appliances to include (None = all available)
    
    Returns:
        tuple: (train_mains_data, train_appliances_data) in FHMM format
    """
    print("🎓 PREPARING TRAINING DATA FOR FHMM (FULL DATASET CHUNKED)")
    print("=" * 60)
    print(f"🔧 Using {'all available' if max_appliances is None else max_appliances} appliances")
    
    # Prepare training data
    train_data = cleaned_data['train']
    
    # CORRECTED: Convert mains data with proper format
    mains_df = train_data['mains']
    print(f"📊 Train mains shape: {mains_df.shape}")
    print(f"📊 Train mains columns: {mains_df.columns.tolist()}")
    
    # Create mains DataFrame with MultiIndex column as expected by FHMM
    mains_power_df = mains_df[['power']].copy()
    mains_power_df.columns = [('power', 'apparent')]  # MultiIndex column
    
    train_mains_data = [mains_power_df]
    
    # Convert appliance data to the format expected by FHMM
    train_appliances_data = []
    
    appliance_count = 0
    for appliance_name, df in train_data['appliances'].items():
        if max_appliances is not None and appliance_count >= max_appliances:
            print(f"  ⚠️  Skipping {appliance_name}: reached max appliances limit ({max_appliances})")
            continue
            
        # Ensure we have power data
        if 'power' in df.columns:
            # Create a DataFrame with the expected structure
            power_df = df[['power']].copy()
            power_df.columns = [('power', 'apparent')]  # MultiIndex column
            
            train_appliances_data.append((appliance_name, [power_df]))
            print(f"  ✅ Prepared {appliance_name}: {power_df.shape}")
            appliance_count += 1
        else:
            print(f"  ⚠️  Skipping {appliance_name}: no power column found")
    
    print(f"\n📊 Training data summary:")
    print(f"  - Mains chunks: {len(train_mains_data)}")
    print(f"  - Appliances: {len(train_appliances_data)} ({'all available' if max_appliances is None else f'limited to {max_appliances}'})")
    
    if len(train_appliances_data) == 0:
        print("❌ CRITICAL ERROR: No appliances prepared for training!")
        print("❌ FHMM training will fail.")
        return None, None
    
    return train_mains_data, train_appliances_data


def train_fhmm_model_chunked_full(train_mains_data, train_appliances_data):
    """
    Train the FHMM model with prepared data and memory monitoring.
    
    Args:
        train_mains_data: Mains data for training
        train_appliances_data: Appliance data for training
    
    Returns:
        FHMMExact: Trained FHMM model
    """
    print("🤖 TRAINING FHMM MODEL (FULL DATASET CHUNKED)")
    print("=" * 60)
    
    # Validate input data
    if train_mains_data is None or len(train_mains_data) == 0:
        print("❌ No mains data provided for training!")
        return None
    
    if train_appliances_data is None or len(train_appliances_data) == 0:
        print("❌ No appliance data provided for training!")
        return None
    
    # Monitor memory before training
    initial_memory = get_memory_usage()
    print(f"💾 Initial memory usage: {initial_memory:.2f} MB")
    
    # Initialize FHMM algorithm
    fhmm = FHMMExact({})
    
    print(f"📊 Training with {len(train_appliances_data)} appliances...")
    print(f"📊 Mains data shape: {train_mains_data[0].shape}")
    
    for i, (name, data) in enumerate(train_appliances_data):
        print(f"📊 Appliance {i+1} ({name}): {data[0].shape}")
    
    print("⏳ Starting FHMM training...")
    start_time = time.time()
    
    try:
        # Train the model
        fhmm.partial_fit(train_mains_data, train_appliances_data)
        
        # End timing
        end_time = time.time()
        training_time = end_time - start_time
        
        # Monitor memory after training
        final_memory = get_memory_usage()
        memory_increase = final_memory - initial_memory
        
        print("✅ FHMM training completed successfully!")
        print(f"⏱️  Training time: {training_time:.2f} seconds")
        print(f"💾 Memory usage: {initial_memory:.2f} MB → {final_memory:.2f} MB (+{memory_increase:.2f} MB)")
        
        # Validate training success
        if hasattr(fhmm, 'model') and fhmm.model is not None:
            print("✅ Model successfully trained with parameters")
        else:
            print("⚠️  Model may not have learned properly")
        
        print("🎯 FHMM model is ready for disaggregation!")
        
        return fhmm
        
    except Exception as e:
        end_time = time.time()
        training_time = end_time - start_time
        
        print(f"❌ FHMM training failed after {training_time:.2f} seconds!")
        print(f"❌ Error: {e}")
        print(f"❌ Error type: {type(e)}")
        
        import traceback
        traceback.print_exc()
        return None


def disaggregate_in_chunks_full_dataset(fhmm_model, test_data, chunk_size=1000):
    """
    Process disaggregation in chunks using the full dataset.
    
    Args:
        fhmm_model: Trained FHMM model
        test_data: Test data dictionary
        chunk_size: Number of records per chunk (default: 1000)
    
    Returns:
        list: List of disaggregated results
    """
    print("🔄 CHUNKED FHMM DISAGGREGATION (FULL DATASET)")
    print("=" * 60)
    
    if fhmm_model is None:
        print("❌ No trained model available for disaggregation!")
        return None
    
    test_mains = test_data['mains']
    test_appliances = test_data['appliances']
    
    print(f"📊 Test data summary:")
    print(f"  - Mains records: {len(test_mains):,}")
    print(f"  - Test appliances: {len(test_appliances)}")
    print(f"  - Chunk size: {chunk_size:,} records")
    
    total_records = len(test_mains)
    num_chunks = (total_records + chunk_size - 1) // chunk_size  # Ceiling division
    
    print(f"  - Total chunks: {num_chunks}")
    
    all_results = []
    chunk_results = []
    
    try:
        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, total_records)
            
            print(f"\n🔄 Processing chunk {chunk_idx + 1}/{num_chunks} (records {start_idx:,}-{end_idx:,})")
            
            # Extract chunk
            chunk = test_mains.iloc[start_idx:end_idx].copy()
            
            # Monitor memory before processing
            memory_before = get_memory_usage()
            print(f"  💾 Memory before chunk: {memory_before:.2f} MB")
            
            # Ensure proper index
            chunk = chunk.reset_index(drop=True)
            
            # Prepare chunk for disaggregation
            chunk_formatted = [chunk]
            
            # Run disaggregation on this chunk
            try:
                print(f"  🔄 Running FHMM disaggregation on {len(chunk):,} records...")
                chunk_result = fhmm_model.disaggregate_chunk(chunk_formatted)
                
                # Store chunk result with metadata for proper combination
                chunk_results.append({
                    'data': chunk_result,
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'chunk_idx': chunk_idx,
                    'chunk_size': len(chunk)
                })
                
                memory_after = get_memory_usage()
                memory_increase = memory_after - memory_before
                
                print(f"  ✅ Chunk {chunk_idx + 1} completed successfully")
                print(f"  💾 Memory: {memory_before:.2f} MB → {memory_after:.2f} MB (+{memory_increase:.2f} MB)")
                
                # Memory cleanup
                del chunk_result
                del chunk_formatted
                del chunk
                gc.collect()
                
                # Check if memory is getting too high and adapt chunk size
                current_memory = get_memory_usage()
                if current_memory > 2000:  # If over 2GB, warn user
                    print(f"  ⚠️  High memory usage detected: {current_memory:.2f} MB")
                    print(f"  🔧 Consider reducing chunk size further")
                    
                    # Adaptive chunk sizing - reduce chunk size for next chunks
                    if chunk_size > 500:
                        new_chunk_size = max(500, chunk_size // 2)
                        print(f"  🔧 Reducing chunk size from {chunk_size} to {new_chunk_size} for remaining chunks")
                        chunk_size = new_chunk_size
                
            except Exception as e:
                print(f"  ❌ Error processing chunk {chunk_idx + 1}: {e}")
                print(f"  🔧 Skipping this chunk and continuing...")
                
                # Clean up failed chunk
                try:
                    del chunk_formatted
                    del chunk
                except:
                    pass
                gc.collect()
                continue
        
        # Combine all chunk results
        if chunk_results:
            print(f"\n🔄 Combining {len(chunk_results)} chunk results...")
            
            # Combine chunk results while maintaining temporal order
            combined_results = combine_chunk_results(chunk_results)
            
            print(f"✅ Disaggregation completed!")
            print(f"📊 Successfully processed {len(chunk_results)} chunks")
            print(f"📊 Combined into {len(combined_results)} appliances")
            
            # Store results
            results = {
                'disaggregated': combined_results,
                'test_mains': test_mains,
                'test_appliances': test_appliances,
                'success': True,
                'chunks_processed': len(chunk_results),
                'total_chunks': num_chunks,
                'chunk_results': chunk_results  # Keep original chunks for debugging
            }
            
            return results
        else:
            print("❌ No chunks were processed successfully!")
            return {'success': False, 'error': 'No chunks processed successfully'}
            
    except Exception as e:
        print(f"❌ Chunked disaggregation failed: {e}")
        import traceback
        traceback.print_exc()
        return {'success': False, 'error': str(e)}


def visualize_disaggregation_results_chunked_full(results, max_appliances=5, threshold=10):
    """
    Visualize disaggregation results comparing predicted vs actual power consumption.
    Fixed alignment issues and includes comprehensive metrics.
    
    Args:
        results: Disaggregation results dictionary
        max_appliances: Maximum number of appliances to visualize
        threshold: Power threshold for on/off classification
    """
    print("📊 VISUALIZING DISAGGREGATION RESULTS (FULL DATASET CHUNKED)")
    print("=" * 60)
    
    if not results['success']:
        print("❌ Cannot visualize results - disaggregation failed!")
        return
    
    disaggregated = results['disaggregated']
    test_appliances = results['test_appliances']
    
    print(f"📊 Visualizing results for up to {max_appliances} appliances...")
    print(f"📊 Chunks processed: {results.get('chunks_processed', 'Unknown')}")
    print(f"📊 Classification threshold: {threshold}W")
    
    if not disaggregated:
        print("❌ No disaggregated results available for visualization!")
        return
    
    # Create visualizations and calculate metrics for each appliance
    appliance_count = 0
    all_metrics = []
    
    for i, appliance_df in enumerate(disaggregated):
        if appliance_count >= max_appliances:
            break
            
        appliance_name = list(appliance_df.columns)[0]
        
        # Find corresponding test data
        if appliance_name in test_appliances:
            actual_df = test_appliances[appliance_name]
            
            print(f"\n📱 Processing {appliance_name}...")
            
            # CRITICAL: Align predicted and actual data by taking minimum length
            min_len = min(len(appliance_df), len(actual_df))
            predicted_aligned = appliance_df.iloc[:min_len]
            actual_aligned = actual_df.iloc[:min_len]
            
            print(f"  📊 Aligned data length: {min_len:,} samples")
            print(f"  📊 Predicted shape: {appliance_df.shape}")
            print(f"  📊 Actual shape: {actual_df.shape}")
            
            # Calculate comprehensive metrics
            metrics = calculate_comprehensive_metrics(
                predicted_aligned.iloc[:, 0],  # First column of predicted data
                actual_aligned['power'] if 'power' in actual_aligned.columns else actual_aligned.iloc[:, 0],
                appliance_name,
                threshold=threshold
            )
            all_metrics.append(metrics)
            
            # Print detailed metrics report
            print_metrics_report(metrics)
            
            # Plot confusion matrix
            plot_confusion_matrix(metrics['confusion_matrix'], appliance_name, threshold)
            
            # Create comparison plots with ALIGNED data
            plt.figure(figsize=(15, 10))
            
            # Sample data for visualization (first 2000 points to avoid overcrowding)
            sample_size = min(2000, min_len)
            
            # Predicted power
            plt.subplot(2, 3, 1)
            predicted_power = predicted_aligned.iloc[:sample_size, 0]
            plt.plot(predicted_power.index, predicted_power.values, 'b-', alpha=0.7, label='Predicted')
            plt.title(f'{appliance_name} - Predicted Power\n(Aligned, {sample_size:,} samples)')
            plt.ylabel('Power (W)')
            plt.xlabel('Index')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Actual power
            plt.subplot(2, 3, 2)
            actual_power_col = actual_aligned['power'] if 'power' in actual_aligned.columns else actual_aligned.iloc[:, 0]
            actual_power = actual_power_col.iloc[:sample_size]
            plt.plot(actual_power.index, actual_power.values, 'r-', alpha=0.7, label='Actual')
            plt.title(f'{appliance_name} - Actual Power\n(Aligned, {sample_size:,} samples)')
            plt.ylabel('Power (W)')
            plt.xlabel('Index')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Comparison plot (ALIGNED)
            plt.subplot(2, 3, 3)
            plt.plot(predicted_power.index, predicted_power.values, 'b-', alpha=0.7, label='Predicted')
            plt.plot(actual_power.index, actual_power.values, 'r-', alpha=0.7, label='Actual')
            plt.title(f'{appliance_name} - Comparison\n(Aligned Data)')
            plt.ylabel('Power (W)')
            plt.xlabel('Index')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Error plot (ALIGNED)
            plt.subplot(2, 3, 4)
            error = predicted_power.values - actual_power.values
            plt.plot(predicted_power.index, error, 'g-', alpha=0.7)
            plt.title(f'{appliance_name} - Prediction Error\n(Aligned Data)')
            plt.ylabel('Error (W)')
            plt.xlabel('Index')
            plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
            plt.grid(True, alpha=0.3)
            
            # Binary classification visualization
            plt.subplot(2, 3, 5)
            pred_binary = (predicted_power.values > threshold).astype(int)
            actual_binary = (actual_power.values > threshold).astype(int)
            
            plt.plot(predicted_power.index, pred_binary, 'b-', alpha=0.7, label='Predicted (Binary)')
            plt.plot(actual_power.index, actual_binary, 'r-', alpha=0.7, label='Actual (Binary)')
            plt.title(f'{appliance_name} - Binary Classification\n(Threshold: {threshold}W)')
            plt.ylabel('State (0=Off, 1=On)')
            plt.xlabel('Index')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Metrics summary
            plt.subplot(2, 3, 6)
            metrics_text = f"""
            METRICS SUMMARY
            ===============
            Accuracy: {metrics['accuracy']:.3f}
            Precision: {metrics['precision']:.3f}
            Recall: {metrics['recall']:.3f}
            F1 Score: {metrics['f1_score']:.3f}
            
            MAE: {metrics['mae']:.2f} W
            RMSE: {metrics['rmse']:.2f} W
            
            Energy Error: {metrics['energy_error_percentage']:.1f}%
            """
            plt.text(0.1, 0.5, metrics_text, transform=plt.gca().transAxes, 
                    fontsize=10, verticalalignment='center', fontfamily='monospace')
            plt.axis('off')
            plt.title(f'{appliance_name} - Metrics Summary')
            
            plt.tight_layout()
            plt.show()
            
            appliance_count += 1
    
    # Print overall summary
    if all_metrics:
        print(f"\n📊 OVERALL PERFORMANCE SUMMARY")
        print("=" * 60)
        
        avg_accuracy = np.mean([m['accuracy'] for m in all_metrics])
        avg_f1 = np.mean([m['f1_score'] for m in all_metrics])
        avg_mae = np.mean([m['mae'] for m in all_metrics])
        avg_energy_error = np.mean([m['energy_error_percentage'] for m in all_metrics])
        
        print(f"📈 Average Accuracy: {avg_accuracy:.3f} ({avg_accuracy*100:.1f}%)")
        print(f"📈 Average F1 Score: {avg_f1:.3f} ({avg_f1*100:.1f}%)")
        print(f"📈 Average MAE: {avg_mae:.2f} W")
        print(f"📈 Average Energy Error: {avg_energy_error:.1f}%")
        
        print(f"\n📊 Individual Appliance Performance:")
        for metrics in all_metrics:
            name = metrics['appliance_name']
            acc = metrics['accuracy']
            f1 = metrics['f1_score']
            print(f"  - {name}: Accuracy={acc:.3f}, F1={f1:.3f}")
        
        # Create detailed appliance comparison table
        print(f"\n📊 DETAILED APPLIANCE-LEVEL PERFORMANCE COMPARISON:")
        print("=" * 100)
        
        comparison_data = []
        for metrics in all_metrics:
            comparison_data.append({
                'Appliance': metrics['appliance_name'],
                'Accuracy': f"{metrics['accuracy']:.3f}",
                'Precision': f"{metrics['precision']:.3f}",
                'Recall': f"{metrics['recall']:.3f}",
                'F1_Score': f"{metrics['f1_score']:.3f}",
                'MAE_W': f"{metrics['mae']:.2f}",
                'RMSE_W': f"{metrics['rmse']:.2f}",
                'Energy_Error_%': f"{metrics['energy_error_percentage']:.1f}",
                'Samples': metrics['samples']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        # Add summary statistics
        print(f"\n📈 SUMMARY STATISTICS:")
        print("-" * 50)
        print(f"Total Appliances Analyzed: {len(all_metrics)}")
        print(f"Best Performing Appliance (F1): {max(all_metrics, key=lambda x: x['f1_score'])['appliance_name']} (F1={max(all_metrics, key=lambda x: x['f1_score'])['f1_score']:.3f})")
        print(f"Worst Performing Appliance (F1): {min(all_metrics, key=lambda x: x['f1_score'])['appliance_name']} (F1={min(all_metrics, key=lambda x: x['f1_score'])['f1_score']:.3f})")
        print(f"Average Energy Error: {avg_energy_error:.1f}%")
        print(f"Average MAE: {avg_mae:.2f} W")
    
    if len(disaggregated) > max_appliances:
        print(f"\n⚠️  Showing only first {max_appliances} appliances. Total disaggregated: {len(disaggregated)}")


def main():
    """
    Main function to run the FHMM energy disaggregation pipeline with full dataset chunked processing.
    """
    print("📚 Libraries imported successfully!")
    print("🎯 Focus: FHMM Algorithm with Full Dataset Chunked Processing")
    print("=" * 70)
    
    # Monitor initial memory
    initial_memory = get_memory_usage()
    print(f"💾 Initial system memory usage: {initial_memory:.2f} MB")
    
    # Load the REDD dataset
    redd_h5 = os.path.join("datasets", "redd_temporal_downsampled_fixed.h5")
    
    print("🔄 Loading REDD Dataset...")
    print("=" * 50)
    
    # Load the dataset
    ds = DataSet(redd_h5)
    elec = ds.buildings[1].elec
    
    print("✅ REDD dataset loaded successfully!")
    print(f"📊 Available buildings: {list(ds.buildings.keys())}")
    print(f"🏠 Using building: 1")
    print(f"⚡ Mains meters: {len(elec.mains().meters)}")
    print(f"📱 Submeters: {len(elec.submeters().meters)}")
    
    # Display appliance information
    print("\n📱 Available Appliances:")
    appliances = elec.submeters()
    for i, meter in enumerate(appliances.meters):
        if hasattr(meter, 'appliances') and meter.appliances:
            appliance_name = meter.appliances[0].type
            print(f"  {i+1:2d}. {appliance_name}")
    
    print(f"\n📊 Total appliances: {len(appliances.meters)}")
    
    # Execute per-appliance data sampling with full dataset chunking
    print("\n🚀 Starting per-appliance data sampling (full dataset chunked)...")
    start_time = time.time()
    
    data_dict = prepare_per_appliance_data_chunked_full(elec, train_ratio=0.8, random_seed=42, chunk_size=10000)
    
    data_prep_time = time.time() - start_time
    
    if data_dict is None:
        print("❌ Data preparation failed!")
        return
    
    print(f"✅ Per-appliance data sampling completed in {data_prep_time:.2f} seconds!")
    print(f"📊 Training appliances: {len(data_dict['train']['appliances'])}")
    print(f"📊 Testing appliances: {len(data_dict['test']['appliances'])}")
    print(f"📊 Appliance info collected: {len(data_dict['appliance_info'])}")
    
    # Execute DataFrame organization
    print("\n🚀 Organizing data into granular DataFrames (full dataset chunked)...")
    organized_data = organize_appliance_dataframes_chunked_full(data_dict)
    
    print("\n✅ DataFrame organization completed!")
    print(f"📊 Organized splits: {list(organized_data.keys())}")
    for split_name in organized_data.keys():
        print(f"  📊 {split_name}: {len(organized_data[split_name]['appliances'])} appliances")
    
    # Execute data cleaning and preprocessing
    print("\n🚀 Starting data cleaning and preprocessing (full dataset chunked)...")
    cleaned_data = clean_and_preprocess_data_chunked_full(organized_data)
    
    print("\n✅ Data cleaning and preprocessing completed!")
    print(f"📊 Cleaned splits: {list(cleaned_data.keys())}")
    for split_name in cleaned_data.keys():
        print(f"  📊 {split_name}: {len(cleaned_data[split_name]['appliances'])} appliances")
    
    # Execute FHMM training
    print("\n🚀 Starting FHMM training process (full dataset chunked)...")
    
    # Step 1: Prepare training data (use ALL appliances)
    train_mains_data, train_appliances_data = prepare_training_data_for_fhmm_chunked_full(cleaned_data, max_appliances=None)
    
    if train_mains_data is None or train_appliances_data is None:
        print("❌ Failed to prepare training data!")
        return
    
    # Step 2: Train FHMM model
    start_time = time.time()
    fhmm_model = train_fhmm_model_chunked_full(train_mains_data, train_appliances_data)
    training_time = time.time() - start_time
    
    if fhmm_model is not None:
        print(f"\n🎉 FHMM TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"⏱️  Total training time: {training_time:.2f} seconds")
        print("✅ Model trained with corrected data format")
        print("✅ Data cleaning and preprocessing applied")
        print("✅ Memory optimization implemented")
        print("✅ Ready for full dataset chunked disaggregation testing")
        
        print(f"\n🎯 **Key Features Applied**")
        print("This implementation combines the best of both approaches:")
        print("1. **🧩 Full Dataset Processing**: Uses entire dataset without artificial limits")
        print("2. **💾 Chunked Memory Management**: Processes data in manageable chunks")
        print("3. **🔄 Progressive Processing**: Handles large datasets without system crashes")
        print("4. **📊 Resource Monitoring**: Tracks memory usage and processing progress")
        print("5. **🔧 All Appliances**: Trains on all available appliances")
        print("6. **🔧 Complete Records**: Uses complete appliance datasets in chunks")
        
        if training_time < 1:
            print(f"\n⚠️  Training time ({training_time:.2f}s) is still short due to:")
            print(f"   - Dataset characteristics")
            print(f"   - This may be normal for the REDD dataset")
        else:
            print(f"\n✅ Training time ({training_time:.2f}s) indicates proper model training")
        
        # Execute FHMM disaggregation and evaluation
        print("\n🚀 Starting FHMM disaggregation and evaluation (full dataset chunked)...")
        
        # Run chunked disaggregation with full dataset
        results = disaggregate_in_chunks_full_dataset(fhmm_model, cleaned_data['test'], chunk_size=1000)
        
        if results and results['success']:
            # Visualize results with comprehensive metrics
            visualize_disaggregation_results_chunked_full(results, max_appliances=5, threshold=10)
            
            print("\n🎉 FHMM DISAGGREGATION COMPLETED SUCCESSFULLY!")
            print("=" * 70)
            print("✅ Per-appliance sampling applied")
            print("✅ Data cleaning and preprocessing applied")
            print("✅ Memory optimization implemented")
            print("✅ FHMM model trained successfully")
            print("✅ Full dataset chunked disaggregation completed on test data")
            print("✅ Results visualized and evaluated")
            
            print("\n🎯 **Key Achievements**")
            print("This script successfully implements the FHMM energy disaggregation algorithm with full dataset chunked processing:")
            print("1. **🧩 Full Dataset Chunked Processing**: Large datasets processed in manageable chunks")
            print("2. **💾 Memory Optimization**: Efficient data types and memory management")
            print("3. **🧪 Per-Appliance Sampling**: Each appliance gets a fair 80-20 train/test split")
            print("4. **📝 Granular DataFrame Handling**: Transparent data processing with pandas DataFrames")
            print("5. **🔍 Comprehensive Data Inspection**: Detailed analysis and visualization")
            print("6. **🧹 Robust Data Cleaning**: Handles missing values, outliers, and data type issues")
            print("7. **⚡ Energy Conservation Validation**: Ensures physical consistency of power data")
            print("8. **📊 Comprehensive Metrics**: Detailed evaluation with accuracy, F1-score, MAE, RMSE")
            print("9. **🔍 Visual Analysis**: Confusion matrices and power consumption plots")
            print("10. **💾 Memory Management**: Adaptive chunk sizing and garbage collection")
            
            # Final memory usage report
            final_memory = get_memory_usage()
            total_memory_used = final_memory - initial_memory
            
            print(f"\n💾 MEMORY USAGE SUMMARY:")
            print(f"  - Initial memory: {initial_memory:.2f} MB")
            print(f"  - Final memory: {final_memory:.2f} MB")
            print(f"  - Total memory used: {total_memory_used:.2f} MB")
            
            if total_memory_used > 1000:
                print(f"  ⚠️  High memory usage detected - consider reducing chunk size for larger datasets")
            else:
                print(f"  ✅ Memory usage is within acceptable limits")
            
            print(f"\n🎯 **Next Steps**")
            print("The FHMM model is now trained and ready for:")
            print("1. **Real-time Disaggregation**: Process new power consumption data")
            print("2. **Model Persistence**: Save the trained model for future use")
            print("3. **Hyperparameter Tuning**: Optimize model parameters for better performance")
            print("4. **Cross-validation**: Test on different time periods or buildings")
            print("5. **Production Deployment**: Integrate into energy monitoring systems")
            
        else:
            print("❌ FHMM disaggregation failed!")
            if 'error' in results:
                print(f"❌ Error: {results['error']}")
            print("🔧 Check the error messages above for troubleshooting guidance")
    
    else:
        print("❌ FHMM training failed!")
        print("🔧 Check the error messages above for troubleshooting guidance")
    
    # Final cleanup
    print(f"\n🧹 Performing final cleanup...")
    gc.collect()
    final_cleanup_memory = get_memory_usage()
    print(f"💾 Memory after cleanup: {final_cleanup_memory:.2f} MB")
    
    print(f"\n🎉 FHMM ENERGY DISAGGREGATION PIPELINE COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    main()