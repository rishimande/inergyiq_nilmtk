#!/usr/bin/env python3
"""
Prepare reduced dataset for FHMM disaggregation.

Run this script first to create the reduced dataset from the original REDD dataset.
"""
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dataset_reduction import temporal_downsampling


def main():
    """Create a reduced dataset for FHMM disaggregation."""
    print("🔄 Preparing Reduced Dataset for FHMM Disaggregation")
    print("=" * 60)
    
    # Define paths
    original_h5 = os.path.join("datasets", "redd.h5")
    output_h5 = os.path.join("datasets", "redd_temporal_downsampled_fixed.h5")
    
    # Check if original dataset exists
    if not os.path.exists(original_h5):
        print(f"❌ Original dataset not found: {original_h5}")
        print("\n📝 Instructions:")
        print("1. Download the REDD dataset")
        print("2. Place 'redd.h5' in the 'datasets/' directory")
        print("3. Run this script again")
        return
    
    print(f"📊 Original dataset: {original_h5}")
    print(f"📊 Output dataset: {output_h5}")
    print(f"📊 Dataset size: {os.path.getsize(original_h5) / (1024*1024):.1f} MB")
    print()
    
    # Create reduced dataset
    print("🔄 Creating reduced dataset...")
    summary = temporal_downsampling(
        original_h5_path=original_h5,
        output_h5_path=output_h5,
        downsampling_factor=2  # 50% reduction (every 2nd point)
    )
    
    print(f"\n✅ Dataset created successfully!")
    print(f"📊 Output file: {output_h5}")
    print(f"📊 Reduction: {summary['overall_reduction_percentage']:.1f}%")
    print(f"📊 Sampling rate: {summary['sampling_rate_change']}")
    print(f"\n🎯 You can now run: python src/fhmm_disaggregation.py")


if __name__ == "__main__":
    main()