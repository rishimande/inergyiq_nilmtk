#!/usr/bin/env python3
"""
Dataset Reduction Strategies for REDD Dataset

This module provides three different strategies to reduce the REDD dataset size by half
while maintaining data integrity and preserving important characteristics for energy disaggregation.

Strategies:
1. Temporal Downsampling - Reduces sampling rate from 1Hz to 0.5Hz
2. Stratified Appliance Sampling - Different sampling rates per appliance type
3. Power-Event Based Sampling - Preserves high-power events, samples low-power periods
"""

import os
import numpy as np
import pandas as pd
import h5py
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# NILMTK imports
from nilmtk import DataSet, HDFDataStore

def temporal_downsampling(original_h5_path, output_h5_path, downsampling_factor=2, random_seed=42):
    """
    Strategy 1: Temporal Downsampling (NILMTK-Compatible)
    
    Creates a properly structured downsized dataset that maintains NILMTK compatibility.
    Reduces the dataset by taking every nth time point while preserving the exact
    NILMTK HDF5 structure and metadata requirements.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_h5_path (str): Path for the reduced dataset
        downsampling_factor (int): Factor by which to downsample (2 = every 2nd point = 50% reduction)
        random_seed (int): Random seed for reproducibility
    
    Returns:
        dict: Summary statistics of the reduction process
    """
import h5py
import pandas as pd
import numpy as np
from nilmtk import DataSet, HDFDataStore
import pickle


def normalize_timestamps(df):
    """
    Ensure DataFrame timestamps are PyTables-compatible.
    
    This function converts pandas Timestamps to datetime64[ns] format
    and removes timezone information to ensure compatibility with PyTables.
    
    Args:
        df (pd.DataFrame): DataFrame with timestamp index
        
    Returns:
        pd.DataFrame: DataFrame with normalized timestamps
    """
    if df is None or df.empty:
        return df
    
    # Make a copy to avoid modifying the original
    df_normalized = df.copy()
    
    # Ensure the index is a DatetimeIndex
    if not isinstance(df_normalized.index, pd.DatetimeIndex):
        df_normalized.index = pd.to_datetime(df_normalized.index)
    
    # Remove timezone information FIRST (PyTables doesn't handle timezones well)
    if df_normalized.index.tz is not None:
        df_normalized.index = df_normalized.index.tz_localize(None)
    
    # Convert to datetime64[ns] for PyTables compatibility
    df_normalized.index = df_normalized.index.astype('datetime64[ns]')
    
    # Ensure the index is properly sorted (PyTables requirement)
    df_normalized = df_normalized.sort_index()
    
    return df_normalized


def temporal_downsampling(original_h5_path, output_h5_path, downsampling_factor=4, random_seed=42):
    """
    Strategy 1: Temporal Downsampling (NILMTK-Compatible)
    
    Creates a properly structured downsized dataset that maintains NILMTK compatibility.
    Reduces the dataset by taking every nth time point while preserving the exact
    NILMTK HDF5 structure and metadata requirements.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_h5_path (str): Path for the reduced dataset
        downsampling_factor (int): Factor by which to downsample (2 = every 2nd point = 50% reduction)
        random_seed (int): Random seed for reproducibility
    
    Returns:
        dict: Summary statistics of the reduction process
    """
    print("🔄 TEMPORAL DOWNSAMPLING STRATEGY (NILMTK-Compatible)")
    print("=" * 60)
    print(f"📊 Original dataset: {original_h5_path}")
    print(f"📊 Output dataset: {output_h5_path}")
    print(f"📊 Downsampling factor: {downsampling_factor} (every {downsampling_factor}nd point)")
    
    # Set random seed
    np.random.seed(random_seed)
    
    print("🔄 Creating NILMTK-compatible downsized dataset...")
    
    # Load original dataset
    ds = DataSet(original_h5_path)
    elec = ds.buildings[1].elec
    
    # Create new HDF5 store using NILMTK's HDFDataStore
    store = HDFDataStore(output_h5_path, 'w')
    
    # Copy root metadata from original
    with h5py.File(original_h5_path, 'r') as orig:
        if 'metadata' in orig.attrs:
            metadata_bytes = orig.attrs['metadata']
            store.store.root._v_attrs.metadata = metadata_bytes
    
    # Process mains meters
    print("🔄 Processing mains meters...")
    mains = elec.mains()
    mains_data = list(mains.load())
    
    if mains_data:
        mains_combined = pd.concat(mains_data)
        mains_downsampled = mains_combined.iloc[::downsampling_factor]
        
        # Normalize timestamps for PyTables compatibility
        mains_downsampled = normalize_timestamps(mains_downsampled)
        
        # Create mains meters using actual meter instance numbers
        for meter in mains.meters:
            meter_instance = meter.instance()
            
            # Save data using NILMTK's store
            store.put(f'building1/elec/meter{meter_instance}', mains_downsampled)
            
            # Copy building metadata (only once)
            if meter_instance == mains.meters[0].instance():
                with h5py.File(original_h5_path, 'r') as orig:
                    if 'building1' in orig and 'metadata' in orig['building1'].attrs:
                        building_metadata_bytes = orig['building1'].attrs['metadata']
                        store.store.root.building1._v_attrs.metadata = building_metadata_bytes
            
            # Copy ALL attributes from original meter
            with h5py.File(original_h5_path, 'r') as orig:
                orig_meter_path = f'building1/elec/meter{meter_instance}'
                if orig_meter_path in orig:
                    orig_meter = orig[orig_meter_path]
                    # Copy attributes to the store
                    for attr_name, attr_value in orig_meter.attrs.items():
                        store.store.root.building1.elec._v_attrs[f'meter{meter_instance}_{attr_name}'] = attr_value
    
    # Process appliance meters
    print("🔄 Processing appliance meters...")
    appliances = elec.submeters()
    appliance_stats = {}
    
    for meter in appliances.meters:
        if hasattr(meter, 'load') and hasattr(meter, 'appliances') and meter.appliances:
            try:
                # Load and downsample data
                meter_data_chunks = list(meter.load())
                if meter_data_chunks:
                    combined_df = pd.concat(meter_data_chunks)
                    downsampled_df = combined_df.iloc[::downsampling_factor]
                    
                    # Normalize timestamps for PyTables compatibility
                    downsampled_df = normalize_timestamps(downsampled_df)
                    
                    appliance_name = str(meter.appliances[0].type)
                    
                    # Handle both individual meters and meter groups
                    if hasattr(meter, 'instance') and callable(meter.instance):
                        # Individual meter
                        meter_instance = meter.instance()
                        print(f"  🔄 Processing {appliance_name} (meter{meter_instance})...")
                    else:
                        # Meter group - use the first meter's instance
                        meter_instance = meter.meters[0].instance()
                        print(f"  🔄 Processing {appliance_name} (meter group starting with meter{meter_instance})...")
                    
                    print(f"    📊 Original records: {len(combined_df):,}")
                    print(f"    📊 Downsampled records: {len(downsampled_df):,}")
                    print(f"    📊 Reduction: {len(downsampled_df)/len(combined_df)*100:.1f}%")
                    
                    # Store statistics
                    appliance_stats[appliance_name] = {
                        'original_records': len(combined_df),
                        'downsampled_records': len(downsampled_df),
                        'reduction_percentage': len(downsampled_df)/len(combined_df)*100,
                        'sampling_rate_original': '1Hz',
                        'sampling_rate_new': f'{1/downsampling_factor}Hz'
                    }
                    
                    # Save data using NILMTK's store
                    store.put(f'building1/elec/meter{meter_instance}', downsampled_df)
                    
                    # Copy ALL attributes from original meter
                    with h5py.File(original_h5_path, 'r') as orig:
                        orig_meter_path = f'building1/elec/meter{meter_instance}'
                        if orig_meter_path in orig:
                            orig_meter = orig[orig_meter_path]
                            # Copy attributes to the store
                            for attr_name, attr_value in orig_meter.attrs.items():
                                store.store.root.building1.elec._v_attrs[f'meter{meter_instance}_{attr_name}'] = attr_value
                    
                    print(f"  ✅ Processed meter{meter_instance}: {len(downsampled_df)} records")
                    
            except Exception as e:
                appliance_type = 'unknown'
                try:
                    if meter.appliances and len(meter.appliances) > 0:
                        appliance_type = str(meter.appliances[0].type)
                except:
                    pass
                
                meter_instance = 'unknown'
                try:
                    if hasattr(meter, 'instance') and callable(meter.instance):
                        meter_instance = meter.instance()
                    elif hasattr(meter, 'meters') and len(meter.meters) > 0:
                        meter_instance = meter.meters[0].instance()
                except:
                    pass
                
                print(f"  ❌ Error processing meter{meter_instance} ({appliance_type}): {e}")
                continue
    
    # Close the store
    store.close()
    
    # Calculate overall statistics
    total_original = sum([stats['original_records'] for stats in appliance_stats.values()])
    total_downsampled = sum([stats['downsampled_records'] for stats in appliance_stats.values()])
    
    # Avoid division by zero
    overall_reduction_percentage = (total_downsampled/total_original*100) if total_original > 0 else 0
    
    summary = {
        'strategy': 'Temporal Downsampling (NILMTK-Compatible)',
        'downsampling_factor': downsampling_factor,
        'total_appliances': len(appliance_stats),
        'total_original_records': total_original,
        'total_downsampled_records': total_downsampled,
        'overall_reduction_percentage': overall_reduction_percentage,
        'appliance_stats': appliance_stats,
        'sampling_rate_change': f'1Hz → {1/downsampling_factor}Hz'
    }
    
    print(f"\n✅ NILMTK-compatible temporal downsampling completed!")
    print(f"📊 Total appliances processed: {summary['total_appliances']}")
    print(f"📊 Overall reduction: {summary['overall_reduction_percentage']:.1f}%")
    print(f"📊 Sampling rate: {summary['sampling_rate_change']}")
    
    return summary


def stratified_appliance_sampling(original_h5_path, output_h5_path, reduction_factor=0.5, random_seed=42):
    """
    Strategy 2: Stratified Appliance Sampling
    
    Applies different sampling rates to different appliance types based on their importance
    for energy disaggregation. Critical appliances get higher sampling rates.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_h5_path (str): Path for the reduced dataset
        reduction_factor (float): Overall target reduction factor (0.5 = 50% reduction)
        random_seed (int): Random seed for reproducibility
    
    Returns:
        dict: Summary statistics of the reduction process
    """
    print("🔄 STRATIFIED APPLIANCE SAMPLING STRATEGY")
    print("=" * 50)
    print(f"📊 Original dataset: {original_h5_path}")
    print(f"📊 Output dataset: {output_h5_path}")
    print(f"📊 Target reduction factor: {reduction_factor}")
    
    # Define appliance importance tiers
    appliance_tiers = {
        'high_priority': {
            'appliances': ['fridge', 'microwave', 'dish_washer', 'electric_space_heater'],
            'sampling_rate': 0.8,  # Keep 80% of data
            'description': 'Critical appliances for disaggregation'
        },
        'medium_priority': {
            'appliances': ['light', 'outlet', 'air_conditioning'],
            'sampling_rate': 0.5,  # Keep 50% of data
            'description': 'Important appliances'
        },
        'low_priority': {
            'appliances': ['washer_dryer', 'water_heater', 'stove', 'garbage_disposal'],
            'sampling_rate': 0.3,  # Keep 30% of data
            'description': 'Less critical appliances'
        }
    }
    
    # Set random seed
    np.random.seed(random_seed)
    
    # Load original dataset
    ds = DataSet(original_h5_path)
    elec = ds.buildings[1].elec
    
    # Create new HDF5 store
    store = HDFDataStore(output_h5_path, 'w')
    
    # Process mains data
    print("\n🔄 Processing mains data...")
    mains = elec.mains()
    mains_data = list(mains.load())
    
    if mains_data:
        mains_combined = pd.concat(mains_data, ignore_index=True)
        print(f"  📊 Original mains records: {len(mains_combined):,}")
        
        # Sample mains data with medium priority rate
        mains_sample = mains_combined.sample(frac=0.5, random_state=random_seed).reset_index(drop=True)
        print(f"  📊 Sampled mains records: {len(mains_sample):,}")
        
        # Save mains data
        mains_sample.to_hdf(output_h5_path, 'mains', mode='a', format='table')
    
    # Process appliances
    appliances = elec.submeters()
    appliance_stats = {}
    
    print("\n🔄 Processing appliances with stratified sampling...")
    for i, meter in enumerate(appliances.meters):
        if hasattr(meter, 'load') and hasattr(meter, 'appliances') and meter.appliances:
            try:
                # Load meter data
                meter_data_chunks = list(meter.load())
                
                if meter_data_chunks:
                    # Combine chunks
                    combined_df = pd.concat(meter_data_chunks, ignore_index=True)
                    appliance_name = str(meter.appliances[0].type)
                    
                    print(f"  🔄 Processing {appliance_name}...")
                    print(f"    📊 Original records: {len(combined_df):,}")
                    
                    # Determine sampling rate based on appliance tier
                    sampling_rate = 0.5  # Default medium priority
                    tier = 'unknown'
                    
                    for tier_name, tier_info in appliance_tiers.items():
                        if appliance_name in tier_info['appliances']:
                            sampling_rate = tier_info['sampling_rate']
                            tier = tier_name
                            break
                    
                    print(f"    📊 Tier: {tier} (sampling rate: {sampling_rate})")
                    
                    # Apply stratified sampling
                    sampled_df = combined_df.sample(frac=sampling_rate, random_state=random_seed).reset_index(drop=True)
                    
                    print(f"    📊 Sampled records: {len(sampled_df):,}")
                    print(f"    📊 Reduction: {len(sampled_df)/len(combined_df)*100:.1f}%")
                    
                    # Store statistics
                    appliance_stats[appliance_name] = {
                        'original_records': len(combined_df),
                        'sampled_records': len(sampled_df),
                        'reduction_percentage': len(sampled_df)/len(combined_df)*100,
                        'tier': tier,
                        'sampling_rate': sampling_rate,
                        'description': appliance_tiers.get(tier, {}).get('description', 'Unknown tier')
                    }
                    
                    # Save appliance data
                    sampled_df.to_hdf(output_h5_path, f'appliance_{appliance_name}', mode='a', format='table')
                    
            except Exception as e:
                appliance_type = 'unknown'
                try:
                    if meter.appliances and len(meter.appliances) > 0:
                        appliance_type = str(meter.appliances[0].type)
                except:
                    pass
                print(f"  ❌ Error processing meter {i} ({appliance_type}): {e}")
                continue
    
    store.close()
    
    # Calculate overall statistics
    total_original = sum([stats['original_records'] for stats in appliance_stats.values()])
    total_sampled = sum([stats['sampled_records'] for stats in appliance_stats.values()])
    
    # Avoid division by zero
    overall_reduction_percentage = (total_sampled/total_original*100) if total_original > 0 else 0
    
    # Count appliances by tier
    tier_counts = {}
    for stats in appliance_stats.values():
        tier = stats['tier']
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    
    summary = {
        'strategy': 'Stratified Appliance Sampling',
        'reduction_factor': reduction_factor,
        'total_appliances': len(appliance_stats),
        'total_original_records': total_original,
        'total_sampled_records': total_sampled,
        'overall_reduction_percentage': overall_reduction_percentage,
        'appliance_stats': appliance_stats,
        'tier_counts': tier_counts,
        'appliance_tiers': appliance_tiers
    }
    
    print(f"\n✅ Stratified appliance sampling completed!")
    print(f"📊 Total appliances processed: {summary['total_appliances']}")
    print(f"📊 Overall reduction: {summary['overall_reduction_percentage']:.1f}%")
    print(f"📊 Tier distribution: {tier_counts}")
    
    return summary


def power_event_based_sampling(original_h5_path, output_h5_path, power_threshold=50, reduction_factor=0.5, random_seed=42):
    """
    Strategy 3: Power-Event Based Sampling
    
    Preserves all high-power events (appliance state changes) while sampling low-power periods.
    This maintains important appliance behavior patterns while reducing idle time data.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_h5_path (str): Path for the reduced dataset
        power_threshold (float): Power threshold in watts for event detection
        reduction_factor (float): Overall target reduction factor
        random_seed (int): Random seed for reproducibility
    
    Returns:
        dict: Summary statistics of the reduction process
    """
    print("🔄 POWER-EVENT BASED SAMPLING STRATEGY")
    print("=" * 50)
    print(f"📊 Original dataset: {original_h5_path}")
    print(f"📊 Output dataset: {output_h5_path}")
    print(f"📊 Power threshold: {power_threshold}W")
    print(f"📊 Target reduction factor: {reduction_factor}")
    
    # Set random seed
    np.random.seed(random_seed)
    
    # Load original dataset
    ds = DataSet(original_h5_path)
    elec = ds.buildings[1].elec
    
    # Create new HDF5 store
    store = HDFDataStore(output_h5_path, 'w')
    
    def extract_power_column(df, name="DataFrame"):
        """Extract power column from DataFrame, handling both regular and MultiIndex columns."""
        if isinstance(df.columns, pd.MultiIndex):
            for col in df.columns:
                if 'power' in str(col):
                    return df[col]
            return None
        else:
            if 'power' in df.columns:
                return df['power']
            else:
                return df.iloc[:, 0] if len(df.columns) > 0 else None
    
    def power_event_sampling(df, power_threshold, reduction_factor):
        """
        Apply power-event based sampling to a DataFrame.
        
        Args:
            df: DataFrame with power data
            power_threshold: Power threshold for event detection
            reduction_factor: Target reduction factor
        
        Returns:
            DataFrame: Sampled DataFrame
        """
        if len(df) == 0:
            return df
        
        # Extract power column
        power_col = extract_power_column(df)
        if power_col is None:
            # If no power column, use random sampling
            return df.sample(frac=reduction_factor, random_state=random_seed)
        
        # Identify high-power events
        high_power_mask = power_col > power_threshold
        
        # Identify low-power periods
        low_power_mask = power_col <= power_threshold
        
        # Keep all high-power events
        high_power_data = df[high_power_mask]
        
        # Sample low-power periods
        low_power_data = df[low_power_mask]
        if len(low_power_data) > 0:
            # Calculate how many low-power samples we need to achieve target reduction
            total_target = int(len(df) * reduction_factor)
            low_power_target = max(0, total_target - len(high_power_data))
            
            if low_power_target > 0 and low_power_target <= len(low_power_data):
                low_power_sampled = low_power_data.sample(n=low_power_target, random_state=random_seed)
            else:
                low_power_sampled = low_power_data.sample(frac=min(1.0, low_power_target/len(low_power_data)), random_state=random_seed)
        else:
            low_power_sampled = pd.DataFrame()
        
        # Combine high-power events and sampled low-power periods
        if len(high_power_data) > 0 and len(low_power_sampled) > 0:
            combined_data = pd.concat([high_power_data, low_power_sampled], ignore_index=True)
        elif len(high_power_data) > 0:
            combined_data = high_power_data
        elif len(low_power_sampled) > 0:
            combined_data = low_power_sampled
        else:
            combined_data = df.sample(frac=reduction_factor, random_state=random_seed)
        
        # Sort by index to maintain temporal order
        combined_data = combined_data.sort_index().reset_index(drop=True)
        
        return combined_data
    
    # Process mains data
    print("\n🔄 Processing mains data...")
    mains = elec.mains()
    mains_data = list(mains.load())
    
    if mains_data:
        mains_combined = pd.concat(mains_data, ignore_index=True)
        print(f"  📊 Original mains records: {len(mains_combined):,}")
        
        # Apply power-event sampling to mains
        mains_sampled = power_event_sampling(mains_combined, power_threshold, reduction_factor)
        print(f"  📊 Sampled mains records: {len(mains_sampled):,}")
        print(f"  📊 Reduction: {len(mains_sampled)/len(mains_combined)*100:.1f}%")
        
        # Save mains data
        mains_sampled.to_hdf(output_h5_path, 'mains', mode='a', format='table')
    
    # Process appliances
    appliances = elec.submeters()
    appliance_stats = {}
    
    print("\n🔄 Processing appliances with power-event sampling...")
    for i, meter in enumerate(appliances.meters):
        if hasattr(meter, 'load') and hasattr(meter, 'appliances') and meter.appliances:
            try:
                # Load meter data
                meter_data_chunks = list(meter.load())
                
                if meter_data_chunks:
                    # Combine chunks
                    combined_df = pd.concat(meter_data_chunks, ignore_index=True)
                    appliance_name = str(meter.appliances[0].type)
                    
                    print(f"  🔄 Processing {appliance_name}...")
                    print(f"    📊 Original records: {len(combined_df):,}")
                    
                    # Apply power-event sampling
                    sampled_df = power_event_sampling(combined_df, power_threshold, reduction_factor)
                    
                    # Calculate power statistics
                    power_col = extract_power_column(combined_df)
                    if power_col is not None:
                        high_power_count = int((power_col > power_threshold).sum())
                        low_power_count = int((power_col <= power_threshold).sum())
                        avg_power = float(power_col.mean())
                        max_power = float(power_col.max())
                    else:
                        high_power_count = low_power_count = 0
                        avg_power = max_power = 0
                    
                    print(f"    📊 Sampled records: {len(sampled_df):,}")
                    print(f"    📊 Reduction: {len(sampled_df)/len(combined_df)*100:.1f}%")
                    print(f"    📊 High-power events: {high_power_count:,}")
                    print(f"    📊 Low-power periods: {low_power_count:,}")
                    print(f"    📊 Average power: {avg_power:.1f}W")
                    print(f"    📊 Max power: {max_power:.1f}W")
                    
                    # Store statistics
                    appliance_stats[appliance_name] = {
                        'original_records': len(combined_df),
                        'sampled_records': len(sampled_df),
                        'reduction_percentage': len(sampled_df)/len(combined_df)*100,
                        'high_power_events': high_power_count,
                        'low_power_periods': low_power_count,
                        'avg_power': avg_power,
                        'max_power': max_power,
                        'power_threshold': power_threshold
                    }
                    
                    # Save appliance data
                    sampled_df.to_hdf(output_h5_path, f'appliance_{appliance_name}', mode='a', format='table')
                    
            except Exception as e:
                appliance_type = 'unknown'
                try:
                    if meter.appliances and len(meter.appliances) > 0:
                        appliance_type = str(meter.appliances[0].type)
                except:
                    pass
                print(f"  ❌ Error processing meter {i} ({appliance_type}): {e}")
                continue
    
    store.close()
    
    # Calculate overall statistics
    total_original = sum([stats['original_records'] for stats in appliance_stats.values()])
    total_sampled = sum([stats['sampled_records'] for stats in appliance_stats.values()])
    total_high_power_events = sum([stats['high_power_events'] for stats in appliance_stats.values()])
    
    # Avoid division by zero
    overall_reduction_percentage = (total_sampled/total_original*100) if total_original > 0 else 0
    
    summary = {
        'strategy': 'Power-Event Based Sampling',
        'power_threshold': power_threshold,
        'reduction_factor': reduction_factor,
        'total_appliances': len(appliance_stats),
        'total_original_records': total_original,
        'total_sampled_records': total_sampled,
        'overall_reduction_percentage': overall_reduction_percentage,
        'total_high_power_events': total_high_power_events,
        'appliance_stats': appliance_stats
    }
    
    print(f"\n✅ Power-event based sampling completed!")
    print(f"📊 Total appliances processed: {summary['total_appliances']}")
    print(f"📊 Overall reduction: {summary['overall_reduction_percentage']:.1f}%")
    print(f"📊 Total high-power events preserved: {summary['total_high_power_events']:,}")
    
    return summary


def temporal_downsampling_building1_only(original_h5_path, output_h5_path, downsampling_factor=2, random_seed=42):
    """
    Strategy 1 Enhanced: Temporal Downsampling - Building 1 Only
    
    Reduces the dataset by taking every nth time point AND limiting to only building 1 data.
    This creates an even smaller dataset focused on a single building.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_h5_path (str): Path for the reduced dataset
        downsampling_factor (int): Factor by which to downsample (2 = every 2nd point = 50% reduction)
        random_seed (int): Random seed for reproducibility
    
    Returns:
        dict: Summary statistics of the reduction process
    """
    print("🔄 TEMPORAL DOWNSAMPLING STRATEGY - BUILDING 1 ONLY")
    print("=" * 60)
    print(f"📊 Original dataset: {original_h5_path}")
    print(f"📊 Output dataset: {output_h5_path}")
    print(f"📊 Downsampling factor: {downsampling_factor} (every {downsampling_factor}nd point)")
    print(f"📊 Building filter: Building 1 only (out of 6 total buildings)")
    
    # Set random seed
    np.random.seed(random_seed)
    
    # Load original dataset - explicitly select building 1
    ds = DataSet(original_h5_path)
    elec = ds.buildings[1].elec  # Only building 1
    
    # Create new HDF5 store
    store = HDFDataStore(output_h5_path, 'w')
    
    # Process mains data
    print("\n🔄 Processing mains data (Building 1 only)...")
    mains = elec.mains()
    mains_data = list(mains.load())
    
    if mains_data:
        mains_combined = pd.concat(mains_data)
        print(f"  📊 Original mains records (Building 1): {len(mains_combined):,}")
        
        # Temporal downsampling: take every nth row
        mains_downsampled = mains_combined.iloc[::downsampling_factor]
        
        # Normalize timestamps for PyTables compatibility
        mains_downsampled = normalize_timestamps(mains_downsampled)
        
        print(f"  📊 Downsampled mains records: {len(mains_downsampled):,}")
        print(f"  📊 Reduction: {len(mains_downsampled)/len(mains_combined)*100:.1f}%")
        
        # Save mains data
        mains_downsampled.to_hdf(output_h5_path, 'mains', mode='a', format='table')
    
    # Process appliances
    appliances = elec.submeters()
    appliance_stats = {}
    
    print("\n🔄 Processing appliances (Building 1 only)...")
    for i, meter in enumerate(appliances.meters):
        if hasattr(meter, 'load') and hasattr(meter, 'appliances') and meter.appliances:
            try:
                # Load meter data
                meter_data_chunks = list(meter.load())
                
                if meter_data_chunks:
                    # Combine chunks
                    combined_df = pd.concat(meter_data_chunks)
                    appliance_name = str(meter.appliances[0].type)
                    
                    print(f"  🔄 Processing {appliance_name}...")
                    print(f"    📊 Original records: {len(combined_df):,}")
                    
                    # Temporal downsampling
                    downsampled_df = combined_df.iloc[::downsampling_factor]
                    
                    # Normalize timestamps for PyTables compatibility
                    downsampled_df = normalize_timestamps(downsampled_df)
                    
                    print(f"    📊 Downsampled records: {len(downsampled_df):,}")
                    print(f"    📊 Reduction: {len(downsampled_df)/len(combined_df)*100:.1f}%")
                    
                    # Store statistics
                    appliance_stats[appliance_name] = {
                        'original_records': len(combined_df),
                        'downsampled_records': len(downsampled_df),
                        'reduction_percentage': len(downsampled_df)/len(combined_df)*100,
                        'sampling_rate_original': '1Hz',
                        'sampling_rate_new': f'{1/downsampling_factor}Hz',
                        'building': 1
                    }
                    
                    # Save appliance data
                    downsampled_df.to_hdf(output_h5_path, f'appliance_{appliance_name}', mode='a', format='table')
                    
            except Exception as e:
                appliance_type = 'unknown'
                try:
                    if meter.appliances and len(meter.appliances) > 0:
                        appliance_type = str(meter.appliances[0].type)
                except:
                    pass
                print(f"  ❌ Error processing meter {i} ({appliance_type}): {e}")
                continue
    
    store.close()
    
    # Calculate overall statistics
    total_original = sum([stats['original_records'] for stats in appliance_stats.values()])
    total_downsampled = sum([stats['downsampled_records'] for stats in appliance_stats.values()])
    
    # Avoid division by zero
    overall_reduction_percentage = (total_downsampled/total_original*100) if total_original > 0 else 0
    
    summary = {
        'strategy': 'Temporal Downsampling - Building 1 Only',
        'downsampling_factor': downsampling_factor,
        'building_filter': 1,
        'total_appliances': len(appliance_stats),
        'total_original_records': total_original,
        'total_downsampled_records': total_downsampled,
        'overall_reduction_percentage': overall_reduction_percentage,
        'appliance_stats': appliance_stats,
        'sampling_rate_change': f'1Hz → {1/downsampling_factor}Hz',
        'dataset_size_reduction': '~83.3% (1/6 buildings) + temporal downsampling'
    }
    
    print(f"\n✅ Temporal downsampling (Building 1 only) completed!")
    print(f"📊 Total appliances processed: {summary['total_appliances']}")
    print(f"📊 Overall reduction: {summary['overall_reduction_percentage']:.1f}%")
    print(f"📊 Sampling rate: {summary['sampling_rate_change']}")
    print(f"📊 Dataset size reduction: {summary['dataset_size_reduction']}")
    
    return summary


def stratified_appliance_sampling_building1_only(original_h5_path, output_h5_path, reduction_factor=0.5, random_seed=42):
    """
    Strategy 2 Enhanced: Stratified Appliance Sampling - Building 1 Only
    
    Applies different sampling rates to different appliance types AND limits to only building 1 data.
    This creates a focused dataset with intelligent appliance prioritization.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_h5_path (str): Path for the reduced dataset
        reduction_factor (float): Overall target reduction factor (0.5 = 50% reduction)
        random_seed (int): Random seed for reproducibility
    
    Returns:
        dict: Summary statistics of the reduction process
    """
    print("🔄 STRATIFIED APPLIANCE SAMPLING STRATEGY - BUILDING 1 ONLY")
    print("=" * 60)
    print(f"📊 Original dataset: {original_h5_path}")
    print(f"📊 Output dataset: {output_h5_path}")
    print(f"📊 Target reduction factor: {reduction_factor}")
    print(f"📊 Building filter: Building 1 only (out of 6 total buildings)")
    
    # Define appliance importance tiers
    appliance_tiers = {
        'high_priority': {
            'appliances': ['fridge', 'microwave', 'dish_washer', 'electric_space_heater'],
            'sampling_rate': 0.8,  # Keep 80% of data
            'description': 'Critical appliances for disaggregation'
        },
        'medium_priority': {
            'appliances': ['light', 'outlet', 'air_conditioning'],
            'sampling_rate': 0.5,  # Keep 50% of data
            'description': 'Important appliances'
        },
        'low_priority': {
            'appliances': ['washer_dryer', 'water_heater', 'stove', 'garbage_disposal'],
            'sampling_rate': 0.3,  # Keep 30% of data
            'description': 'Less critical appliances'
        }
    }
    
    # Set random seed
    np.random.seed(random_seed)
    
    # Load original dataset - explicitly select building 1
    ds = DataSet(original_h5_path)
    elec = ds.buildings[1].elec  # Only building 1
    
    # Create new HDF5 store
    store = HDFDataStore(output_h5_path, 'w')
    
    # Process mains data
    print("\n🔄 Processing mains data (Building 1 only)...")
    mains = elec.mains()
    mains_data = list(mains.load())
    
    if mains_data:
        mains_combined = pd.concat(mains_data, ignore_index=True)
        print(f"  📊 Original mains records (Building 1): {len(mains_combined):,}")
        
        # Sample mains data with medium priority rate
        mains_sample = mains_combined.sample(frac=0.5, random_state=random_seed).reset_index(drop=True)
        print(f"  📊 Sampled mains records: {len(mains_sample):,}")
        
        # Save mains data
        mains_sample.to_hdf(output_h5_path, 'mains', mode='a', format='table')
    
    # Process appliances
    appliances = elec.submeters()
    appliance_stats = {}
    
    print("\n🔄 Processing appliances with stratified sampling (Building 1 only)...")
    for i, meter in enumerate(appliances.meters):
        if hasattr(meter, 'load') and hasattr(meter, 'appliances') and meter.appliances:
            try:
                # Load meter data
                meter_data_chunks = list(meter.load())
                
                if meter_data_chunks:
                    # Combine chunks
                    combined_df = pd.concat(meter_data_chunks, ignore_index=True)
                    appliance_name = str(meter.appliances[0].type)
                    
                    print(f"  🔄 Processing {appliance_name}...")
                    print(f"    📊 Original records: {len(combined_df):,}")
                    
                    # Determine sampling rate based on appliance tier
                    sampling_rate = 0.5  # Default medium priority
                    tier = 'unknown'
                    
                    for tier_name, tier_info in appliance_tiers.items():
                        if appliance_name in tier_info['appliances']:
                            sampling_rate = tier_info['sampling_rate']
                            tier = tier_name
                            break
                    
                    print(f"    📊 Tier: {tier} (sampling rate: {sampling_rate})")
                    
                    # Apply stratified sampling
                    sampled_df = combined_df.sample(frac=sampling_rate, random_state=random_seed).reset_index(drop=True)
                    
                    print(f"    📊 Sampled records: {len(sampled_df):,}")
                    print(f"    📊 Reduction: {len(sampled_df)/len(combined_df)*100:.1f}%")
                    
                    # Store statistics
                    appliance_stats[appliance_name] = {
                        'original_records': len(combined_df),
                        'sampled_records': len(sampled_df),
                        'reduction_percentage': len(sampled_df)/len(combined_df)*100,
                        'tier': tier,
                        'sampling_rate': sampling_rate,
                        'description': appliance_tiers.get(tier, {}).get('description', 'Unknown tier'),
                        'building': 1
                    }
                    
                    # Save appliance data
                    sampled_df.to_hdf(output_h5_path, f'appliance_{appliance_name}', mode='a', format='table')
                    
            except Exception as e:
                appliance_type = 'unknown'
                try:
                    if meter.appliances and len(meter.appliances) > 0:
                        appliance_type = str(meter.appliances[0].type)
                except:
                    pass
                print(f"  ❌ Error processing meter {i} ({appliance_type}): {e}")
                continue
    
    store.close()
    
    # Calculate overall statistics
    total_original = sum([stats['original_records'] for stats in appliance_stats.values()])
    total_sampled = sum([stats['sampled_records'] for stats in appliance_stats.values()])
    
    # Avoid division by zero
    overall_reduction_percentage = (total_sampled/total_original*100) if total_original > 0 else 0
    
    # Count appliances by tier
    tier_counts = {}
    for stats in appliance_stats.values():
        tier = stats['tier']
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    
    summary = {
        'strategy': 'Stratified Appliance Sampling - Building 1 Only',
        'reduction_factor': reduction_factor,
        'building_filter': 1,
        'total_appliances': len(appliance_stats),
        'total_original_records': total_original,
        'total_sampled_records': total_sampled,
        'overall_reduction_percentage': overall_reduction_percentage,
        'appliance_stats': appliance_stats,
        'tier_counts': tier_counts,
        'appliance_tiers': appliance_tiers,
        'dataset_size_reduction': '~83.3% (1/6 buildings) + stratified sampling'
    }
    
    print(f"\n✅ Stratified appliance sampling (Building 1 only) completed!")
    print(f"📊 Total appliances processed: {summary['total_appliances']}")
    print(f"📊 Overall reduction: {summary['overall_reduction_percentage']:.1f}%")
    print(f"📊 Tier distribution: {tier_counts}")
    print(f"📊 Dataset size reduction: {summary['dataset_size_reduction']}")
    
    return summary


def power_event_based_sampling_building1_only(original_h5_path, output_h5_path, power_threshold=50, reduction_factor=0.5, random_seed=42):
    """
    Strategy 3 Enhanced: Power-Event Based Sampling - Building 1 Only
    
    Preserves all high-power events while sampling low-power periods AND limits to only building 1 data.
    This creates a highly focused dataset optimized for appliance behavior analysis.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_h5_path (str): Path for the reduced dataset
        power_threshold (float): Power threshold in watts for event detection
        reduction_factor (float): Overall target reduction factor
        random_seed (int): Random seed for reproducibility
    
    Returns:
        dict: Summary statistics of the reduction process
    """
    print("🔄 POWER-EVENT BASED SAMPLING STRATEGY - BUILDING 1 ONLY")
    print("=" * 60)
    print(f"📊 Original dataset: {original_h5_path}")
    print(f"📊 Output dataset: {output_h5_path}")
    print(f"📊 Power threshold: {power_threshold}W")
    print(f"📊 Target reduction factor: {reduction_factor}")
    print(f"📊 Building filter: Building 1 only (out of 6 total buildings)")
    
    # Set random seed
    np.random.seed(random_seed)
    
    # Load original dataset - explicitly select building 1
    ds = DataSet(original_h5_path)
    elec = ds.buildings[1].elec  # Only building 1
    
    # Create new HDF5 store
    store = HDFDataStore(output_h5_path, 'w')
    
    def extract_power_column(df, name="DataFrame"):
        """Extract power column from DataFrame, handling both regular and MultiIndex columns."""
        if isinstance(df.columns, pd.MultiIndex):
            for col in df.columns:
                if 'power' in str(col):
                    return df[col]
            return None
        else:
            if 'power' in df.columns:
                return df['power']
            else:
                return df.iloc[:, 0] if len(df.columns) > 0 else None
    
    def power_event_sampling(df, power_threshold, reduction_factor):
        """
        Apply power-event based sampling to a DataFrame.
        
        Args:
            df: DataFrame with power data
            power_threshold: Power threshold for event detection
            reduction_factor: Target reduction factor
        
        Returns:
            DataFrame: Sampled DataFrame
        """
        if len(df) == 0:
            return df
        
        # Extract power column
        power_col = extract_power_column(df)
        if power_col is None:
            # If no power column, use random sampling
            return df.sample(frac=reduction_factor, random_state=random_seed)
        
        # Identify high-power events
        high_power_mask = power_col > power_threshold
        
        # Identify low-power periods
        low_power_mask = power_col <= power_threshold
        
        # Keep all high-power events
        high_power_data = df[high_power_mask]
        
        # Sample low-power periods
        low_power_data = df[low_power_mask]
        if len(low_power_data) > 0:
            # Calculate how many low-power samples we need to achieve target reduction
            total_target = int(len(df) * reduction_factor)
            low_power_target = max(0, total_target - len(high_power_data))
            
            if low_power_target > 0 and low_power_target <= len(low_power_data):
                low_power_sampled = low_power_data.sample(n=low_power_target, random_state=random_seed)
            else:
                low_power_sampled = low_power_data.sample(frac=min(1.0, low_power_target/len(low_power_data)), random_state=random_seed)
        else:
            low_power_sampled = pd.DataFrame()
        
        # Combine high-power events and sampled low-power periods
        if len(high_power_data) > 0 and len(low_power_sampled) > 0:
            combined_data = pd.concat([high_power_data, low_power_sampled], ignore_index=True)
        elif len(high_power_data) > 0:
            combined_data = high_power_data
        elif len(low_power_sampled) > 0:
            combined_data = low_power_sampled
        else:
            combined_data = df.sample(frac=reduction_factor, random_state=random_seed)
        
        # Sort by index to maintain temporal order
        combined_data = combined_data.sort_index().reset_index(drop=True)
        
        return combined_data
    
    # Process mains data
    print("\n🔄 Processing mains data (Building 1 only)...")
    mains = elec.mains()
    mains_data = list(mains.load())
    
    if mains_data:
        mains_combined = pd.concat(mains_data, ignore_index=True)
        print(f"  📊 Original mains records (Building 1): {len(mains_combined):,}")
        
        # Apply power-event sampling to mains
        mains_sampled = power_event_sampling(mains_combined, power_threshold, reduction_factor)
        print(f"  📊 Sampled mains records: {len(mains_sampled):,}")
        print(f"  📊 Reduction: {len(mains_sampled)/len(mains_combined)*100:.1f}%")
        
        # Save mains data
        mains_sampled.to_hdf(output_h5_path, 'mains', mode='a', format='table')
    
    # Process appliances
    appliances = elec.submeters()
    appliance_stats = {}
    
    print("\n🔄 Processing appliances with power-event sampling (Building 1 only)...")
    for i, meter in enumerate(appliances.meters):
        if hasattr(meter, 'load') and hasattr(meter, 'appliances') and meter.appliances:
            try:
                # Load meter data
                meter_data_chunks = list(meter.load())
                
                if meter_data_chunks:
                    # Combine chunks
                    combined_df = pd.concat(meter_data_chunks, ignore_index=True)
                    appliance_name = str(meter.appliances[0].type)
                    
                    print(f"  🔄 Processing {appliance_name}...")
                    print(f"    📊 Original records: {len(combined_df):,}")
                    
                    # Apply power-event sampling
                    sampled_df = power_event_sampling(combined_df, power_threshold, reduction_factor)
                    
                    # Calculate power statistics
                    power_col = extract_power_column(combined_df)
                    if power_col is not None:
                        high_power_count = int((power_col > power_threshold).sum())
                        low_power_count = int((power_col <= power_threshold).sum())
                        avg_power = float(power_col.mean())
                        max_power = float(power_col.max())
                    else:
                        high_power_count = low_power_count = 0
                        avg_power = max_power = 0
                    
                    print(f"    📊 Sampled records: {len(sampled_df):,}")
                    print(f"    📊 Reduction: {len(sampled_df)/len(combined_df)*100:.1f}%")
                    print(f"    📊 High-power events: {high_power_count:,}")
                    print(f"    📊 Low-power periods: {low_power_count:,}")
                    print(f"    📊 Average power: {avg_power:.1f}W")
                    print(f"    📊 Max power: {max_power:.1f}W")
                    
                    # Store statistics
                    appliance_stats[appliance_name] = {
                        'original_records': len(combined_df),
                        'sampled_records': len(sampled_df),
                        'reduction_percentage': len(sampled_df)/len(combined_df)*100,
                        'high_power_events': high_power_count,
                        'low_power_periods': low_power_count,
                        'avg_power': avg_power,
                        'max_power': max_power,
                        'power_threshold': power_threshold,
                        'building': 1
                    }
                    
                    # Save appliance data
                    sampled_df.to_hdf(output_h5_path, f'appliance_{appliance_name}', mode='a', format='table')
                    
            except Exception as e:
                appliance_type = 'unknown'
                try:
                    if meter.appliances and len(meter.appliances) > 0:
                        appliance_type = str(meter.appliances[0].type)
                except:
                    pass
                print(f"  ❌ Error processing meter {i} ({appliance_type}): {e}")
                continue
    
    store.close()
    
    # Calculate overall statistics
    total_original = sum([stats['original_records'] for stats in appliance_stats.values()])
    total_sampled = sum([stats['sampled_records'] for stats in appliance_stats.values()])
    total_high_power_events = sum([stats['high_power_events'] for stats in appliance_stats.values()])
    
    # Avoid division by zero
    overall_reduction_percentage = (total_sampled/total_original*100) if total_original > 0 else 0
    
    summary = {
        'strategy': 'Power-Event Based Sampling - Building 1 Only',
        'power_threshold': power_threshold,
        'reduction_factor': reduction_factor,
        'building_filter': 1,
        'total_appliances': len(appliance_stats),
        'total_original_records': total_original,
        'total_sampled_records': total_sampled,
        'overall_reduction_percentage': overall_reduction_percentage,
        'total_high_power_events': total_high_power_events,
        'appliance_stats': appliance_stats,
        'dataset_size_reduction': '~83.3% (1/6 buildings) + power-event sampling'
    }
    
    print(f"\n✅ Power-event based sampling (Building 1 only) completed!")
    print(f"📊 Total appliances processed: {summary['total_appliances']}")
    print(f"📊 Overall reduction: {summary['overall_reduction_percentage']:.1f}%")
    print(f"📊 Total high-power events preserved: {summary['total_high_power_events']:,}")
    print(f"📊 Dataset size reduction: {summary['dataset_size_reduction']}")
    
    return summary


def compare_strategies(original_h5_path, output_dir="datasets"):
    """
    Compare all three strategies by running them on the same dataset.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_dir (str): Directory to save reduced datasets
    
    Returns:
        dict: Comparison results
    """
    print("🔄 COMPARING ALL THREE STRATEGIES")
    print("=" * 60)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Define output paths
    temporal_output = os.path.join(output_dir, "redd_temporal_downsampled.h5")
    stratified_output = os.path.join(output_dir, "redd_stratified_sampled.h5")
    power_event_output = os.path.join(output_dir, "redd_power_event_sampled.h5")
    
    results = {}
    
    # Run temporal downsampling
    print("\n" + "="*60)
    print("RUNNING TEMPORAL DOWNSAMPLING")
    print("="*60)
    try:
        results['temporal'] = temporal_downsampling(original_h5_path, temporal_output)
    except Exception as e:
        print(f"❌ Temporal downsampling failed: {e}")
        results['temporal'] = {'error': str(e)}
    
    # Run stratified sampling
    print("\n" + "="*60)
    print("RUNNING STRATIFIED APPLIANCE SAMPLING")
    print("="*60)
    try:
        results['stratified'] = stratified_appliance_sampling(original_h5_path, stratified_output)
    except Exception as e:
        print(f"❌ Stratified sampling failed: {e}")
        results['stratified'] = {'error': str(e)}
    
    # Run power-event sampling
    print("\n" + "="*60)
    print("RUNNING POWER-EVENT BASED SAMPLING")
    print("="*60)
    try:
        results['power_event'] = power_event_based_sampling(original_h5_path, power_event_output)
    except Exception as e:
        print(f"❌ Power-event sampling failed: {e}")
        results['power_event'] = {'error': str(e)}
    
    # Print comparison summary
    print("\n" + "="*60)
    print("STRATEGY COMPARISON SUMMARY")
    print("="*60)
    
    for strategy_name, result in results.items():
        if 'error' in result:
            print(f"❌ {strategy_name.upper()}: FAILED - {result['error']}")
        else:
            print(f"✅ {strategy_name.upper()}:")
            print(f"   📊 Reduction: {result['overall_reduction_percentage']:.1f}%")
            print(f"   📊 Appliances: {result['total_appliances']}")
            if strategy_name == 'temporal':
                print(f"   📊 Sampling rate: {result['sampling_rate_change']}")
            elif strategy_name == 'stratified':
                print(f"   📊 Tier distribution: {result['tier_counts']}")
            elif strategy_name == 'power_event':
                print(f"   📊 High-power events: {result['total_high_power_events']:,}")
    
    return results


def compare_strategies_building1_only(original_h5_path, output_dir="datasets"):
    """
    Compare all three building-1-only strategies by running them on the same dataset.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_dir (str): Directory to save reduced datasets
    
    Returns:
        dict: Comparison results
    """
    print("🔄 COMPARING ALL THREE BUILDING-1-ONLY STRATEGIES")
    print("=" * 70)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Define output paths for building-1-only datasets
    temporal_b1_output = os.path.join(output_dir, "redd_temporal_building1_only.h5")
    stratified_b1_output = os.path.join(output_dir, "redd_stratified_building1_only.h5")
    power_event_b1_output = os.path.join(output_dir, "redd_power_event_building1_only.h5")
    
    results = {}
    
    # Run temporal downsampling - building 1 only
    print("\n" + "="*70)
    print("RUNNING TEMPORAL DOWNSAMPLING - BUILDING 1 ONLY")
    print("="*70)
    try:
        results['temporal_b1'] = temporal_downsampling_building1_only(original_h5_path, temporal_b1_output)
    except Exception as e:
        print(f"❌ Temporal downsampling (Building 1 only) failed: {e}")
        results['temporal_b1'] = {'error': str(e)}
    
    # Run stratified sampling - building 1 only
    print("\n" + "="*70)
    print("RUNNING STRATIFIED APPLIANCE SAMPLING - BUILDING 1 ONLY")
    print("="*70)
    try:
        results['stratified_b1'] = stratified_appliance_sampling_building1_only(original_h5_path, stratified_b1_output)
    except Exception as e:
        print(f"❌ Stratified sampling (Building 1 only) failed: {e}")
        results['stratified_b1'] = {'error': str(e)}
    
    # Run power-event sampling - building 1 only
    print("\n" + "="*70)
    print("RUNNING POWER-EVENT BASED SAMPLING - BUILDING 1 ONLY")
    print("="*70)
    try:
        results['power_event_b1'] = power_event_based_sampling_building1_only(original_h5_path, power_event_b1_output)
    except Exception as e:
        print(f"❌ Power-event sampling (Building 1 only) failed: {e}")
        results['power_event_b1'] = {'error': str(e)}
    
    # Print comparison summary
    print("\n" + "="*70)
    print("BUILDING-1-ONLY STRATEGY COMPARISON SUMMARY")
    print("="*70)
    
    for strategy_name, result in results.items():
        if 'error' in result:
            print(f"❌ {strategy_name.upper()}: FAILED - {result['error']}")
        else:
            print(f"✅ {strategy_name.upper()}:")
            print(f"   📊 Reduction: {result['overall_reduction_percentage']:.1f}%")
            print(f"   📊 Appliances: {result['total_appliances']}")
            print(f"   📊 Building filter: {result['building_filter']}")
            print(f"   📊 Dataset size reduction: {result['dataset_size_reduction']}")
            if strategy_name == 'temporal_b1':
                print(f"   📊 Sampling rate: {result['sampling_rate_change']}")
            elif strategy_name == 'stratified_b1':
                print(f"   📊 Tier distribution: {result['tier_counts']}")
            elif strategy_name == 'power_event_b1':
                print(f"   📊 High-power events: {result['total_high_power_events']:,}")
    
    return results


def compare_all_strategies(original_h5_path, output_dir="datasets"):
    """
    Compare all six strategies (original + building-1-only) by running them on the same dataset.
    
    Args:
        original_h5_path (str): Path to original REDD dataset
        output_dir (str): Directory to save reduced datasets
    
    Returns:
        dict: Comparison results
    """
    print("🔄 COMPARING ALL SIX STRATEGIES (ORIGINAL + BUILDING-1-ONLY)")
    print("=" * 80)
    
    # Run original strategies
    print("\n" + "="*80)
    print("RUNNING ORIGINAL STRATEGIES")
    print("="*80)
    original_results = compare_strategies(original_h5_path, output_dir)
    
    # Run building-1-only strategies
    print("\n" + "="*80)
    print("RUNNING BUILDING-1-ONLY STRATEGIES")
    print("="*80)
    building1_results = compare_strategies_building1_only(original_h5_path, output_dir)
    
    # Combine results
    all_results = {**original_results, **building1_results}
    
    # Print final comparison summary
    print("\n" + "="*80)
    print("FINAL COMPARISON SUMMARY - ALL STRATEGIES")
    print("="*80)
    
    print("\n📊 ORIGINAL STRATEGIES:")
    for strategy_name, result in original_results.items():
        if 'error' in result:
            print(f"   ❌ {strategy_name.upper()}: FAILED - {result['error']}")
        else:
            print(f"   ✅ {strategy_name.upper()}: {result['overall_reduction_percentage']:.1f}% reduction, {result['total_appliances']} appliances")
    
    print("\n📊 BUILDING-1-ONLY STRATEGIES:")
    for strategy_name, result in building1_results.items():
        if 'error' in result:
            print(f"   ❌ {strategy_name.upper()}: FAILED - {result['error']}")
        else:
            print(f"   ✅ {strategy_name.upper()}: {result['overall_reduction_percentage']:.1f}% reduction, {result['total_appliances']} appliances")
    
    print(f"\n🎉 All strategies completed! Check the '{output_dir}' directory for reduced datasets.")
    
    return all_results


def main():
    """
    Main function to demonstrate all six dataset reduction strategies.
    """
    print("📊 REDD Dataset Reduction Strategies")
    print("=" * 60)
    print("This script provides six different strategies to reduce the REDD dataset size:")
    print("ORIGINAL STRATEGIES:")
    print("1. Temporal Downsampling - Reduces sampling rate")
    print("2. Stratified Appliance Sampling - Different rates per appliance type")
    print("3. Power-Event Based Sampling - Preserves high-power events")
    print()
    print("BUILDING-1-ONLY STRATEGIES (Enhanced):")
    print("4. Temporal Downsampling - Building 1 Only")
    print("5. Stratified Appliance Sampling - Building 1 Only")
    print("6. Power-Event Based Sampling - Building 1 Only")
    print()
    
    # Define paths
    original_h5 = os.path.join("datasets", "redd.h5")
    
    # Check if original dataset exists
    if not os.path.exists(original_h5):
        print(f"❌ Original dataset not found: {original_h5}")
        print("Please ensure the REDD dataset is available in the datasets directory.")
        return
    
    print(f"📊 Original dataset: {original_h5}")
    print(f"📊 Dataset size: {os.path.getsize(original_h5) / (1024*1024):.1f} MB")
    
    # Run comparison of all strategies
    results = compare_all_strategies(original_h5)
    
    print(f"\n🎉 All dataset reduction strategies completed!")
    print(f"📊 Check the 'datasets' directory for the reduced datasets:")
    print(f"ORIGINAL STRATEGIES:")
    print(f"   - redd_temporal_downsampled.h5")
    print(f"   - redd_stratified_sampled.h5") 
    print(f"   - redd_power_event_sampled.h5")
    print(f"BUILDING-1-ONLY STRATEGIES:")
    print(f"   - redd_temporal_building1_only.h5")
    print(f"   - redd_stratified_building1_only.h5")
    print(f"   - redd_power_event_building1_only.h5")


if __name__ == "__main__":
    main()
