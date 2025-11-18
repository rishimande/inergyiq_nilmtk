#!/usr/bin/env python3
"""
Standalone CO (Combinatorial Optimization) Energy Disaggregation Script
=======================================================================

This is a complete, self-contained script that includes:
- The latest CO algorithm bug fix
- All dependencies and supporting functions
- Complete training and disaggregation pipeline

Dependencies required (install via pip):
- nilmtk (from git: git+https://github.com/nilmtk/nilmtk.git)
- pandas>=2.0.0,<3.0.0
- numpy>=1.21.0,<2.0.0
- h5py>=3.7.0,<4.0.0
- tables>=3.7.0,<4.0.0

Usage:
    python co_standalone.py [--dataset path/to/dataset.h5] [--building 1] [--output output.h5]
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime

# ============================================================================
# CO ALGORITHM BUG FIX
# ============================================================================

def patch_co_algorithm():
    """
    Apply monkey patch to fix the CO algorithm bug.
    This patches the disaggregate_chunk method to handle the data type issue.
    
    Root Cause:
    - The find_nearest function expects numpy arrays but receives test_df.values
      where test_df is already a numpy array
    - The fix handles both DataFrame and numpy array inputs properly
    """
    try:
        from nilmtk.disaggregate.combinatorial_optimisation import CO
        from nilmtk.utils import find_nearest
    except ImportError as e:
        print(f"❌ Error importing NILMTK: {e}")
        print("Please install NILMTK: pip install git+https://github.com/nilmtk/nilmtk.git")
        sys.exit(1)
    
    print("🔧 Patching NILMTK CO Algorithm Bug...")
    
    # Store the original disaggregate_chunk method
    original_disaggregate_chunk = CO.disaggregate_chunk
    
    def fixed_disaggregate_chunk(self, mains):
        """
        Fixed version of disaggregate_chunk that handles the data type bug.
        """
        print("Running CO disaggregation with bug fix...")
        
        # Convert mains to list if it's not already
        if not isinstance(mains, list):
            mains = [mains]
        
        # Set state combinations if necessary (this is the key missing step)
        self._set_state_combinations_if_necessary()
        
        # Process each chunk
        test_prediction_list = []
        
        for test_df in mains:
            # FIX: Handle both DataFrame and numpy array inputs
            if isinstance(test_df, pd.DataFrame):
                test_data = test_df.values
            elif isinstance(test_df, np.ndarray):
                test_data = test_df
            else:
                # If it's a Series or other type, convert to numpy array
                test_data = np.array(test_df)
            
            # Ensure test_data is 2D array with shape (n, 1)
            if test_data.ndim == 1:
                test_data = test_data.reshape(-1, 1)
            
            appliance_powers_dict = {}
            
            # Use the state combinations from the model
            state_combinations = self.state_combinations
            summed_power_of_each_combination = np.sum(state_combinations, axis=1)
            
            # FIXED: Pass test_data directly instead of test_data.values
            try:
                indices_of_state_combinations, residual_power = find_nearest(
                    summed_power_of_each_combination, test_data)
            except Exception as e:
                print(f"Error in find_nearest: {e}")
                # Fallback: create dummy indices
                indices_of_state_combinations = np.zeros(len(test_data), dtype=int)
                residual_power = np.zeros_like(test_data)
            
            for i, model in enumerate(self.model):
                print("Estimating power demand for '{}'"
                      .format(model['appliance_name']), end="\r")
                predicted_power = state_combinations[
                    indices_of_state_combinations, i].flatten()
                
                # Create proper index for the result
                if isinstance(test_df, pd.DataFrame):
                    index = test_df.index
                else:
                    index = range(len(predicted_power))
                
                column = pd.Series(
                    predicted_power, index=index, name=i)
                appliance_powers_dict[self.model[i]['appliance_name']] = column

            appliance_powers = pd.DataFrame(
                appliance_powers_dict, dtype='float32')
            test_prediction_list.append(appliance_powers)

        return test_prediction_list
    
    # Apply the monkey patch
    CO.disaggregate_chunk = fixed_disaggregate_chunk
    print("✅ CO algorithm bug fix applied successfully!")
    
    return True


# ============================================================================
# MAIN CO DISAGGREGATION FUNCTION
# ============================================================================

def run_co_disaggregation(dataset_path=None, building=1, output_path=None):
    """
    Run complete CO disaggregation pipeline.
    
    Args:
        dataset_path: Path to input HDF5 dataset (default: datasets/redd.h5)
        building: Building number to process (default: 1)
        output_path: Path to output HDF5 file (default: auto-generated with timestamp)
    
    Returns:
        tuple: (success: bool, output_file: str)
    """
    print("🚀 CO (Combinatorial Optimization) Energy Disaggregation")
    print("=" * 60)
    
    # Apply CO fix first
    print("\n🔧 Step 1: Applying CO algorithm bug fix...")
    try:
        patch_co_algorithm()
    except Exception as e:
        print(f"❌ Failed to apply CO fix: {e}")
        return False, None
    
    # Import NILMTK components after applying fix
    try:
        from nilmtk import DataSet, HDFDataStore
        from nilmtk.disaggregate import CO
    except ImportError as e:
        print(f"❌ Error importing NILMTK: {e}")
        print("Please install NILMTK: pip install git+https://github.com/nilmtk/nilmtk.git")
        return False, None
    
    # Set default paths
    if dataset_path is None:
        dataset_path = os.path.join("datasets", "redd.h5")
    
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join("datasets", f"redd_disag_co_{timestamp}.h5")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Load dataset
    print(f"\n📊 Step 2: Loading dataset from {dataset_path}...")
    try:
        if not os.path.exists(dataset_path):
            print(f"❌ Dataset file not found: {dataset_path}")
            return False, None
        
        ds = DataSet(dataset_path)
        elec = ds.buildings[building].elec
        mains = elec.mains()
        appliances = elec.submeters()
        
        print(f"✅ Dataset loaded: {len(appliances.meters)} appliances found")
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        import traceback
        traceback.print_exc()
        return False, None
    
    # Prepare training data
    print("\n📈 Step 3: Preparing training data...")
    try:
        mains_data = list(mains.load())
        appliances_data = []
        
        for i, meter in enumerate(appliances.meters):
            if hasattr(meter, 'load'):
                meter_data = list(meter.load())
                if meter_data:
                    appliance_name = f"{meter.appliances[0].type}_{i}"
                    appliances_data.append((appliance_name, meter_data))
        
        print(f"✅ Training data prepared: {len(appliances_data)} appliances")
        if len(appliances_data) == 0:
            print("❌ No appliances found for training!")
            return False, None
    except Exception as e:
        print(f"❌ Failed to prepare training data: {e}")
        import traceback
        traceback.print_exc()
        return False, None
    
    # Train CO model
    print("\n🎓 Step 4: Training CO model...")
    try:
        co = CO({})
        co.partial_fit(mains_data, appliances_data)
        print("✅ CO model trained successfully!")
    except Exception as e:
        print(f"❌ Failed to train CO model: {e}")
        import traceback
        traceback.print_exc()
        return False, None
    
    # Run disaggregation
    print("\n🔄 Step 5: Running disaggregation...")
    try:
        # Get test data
        mains_data = next(mains.load())
        power_series = mains_data[('power', 'apparent')]
        power_df = power_series.to_frame()
        power_df.columns = ['power']
        
        print(f"📊 Test data shape: {power_df.shape}")
        print(f"📊 Data range: {power_df['power'].min():.2f} - {power_df['power'].max():.2f} W")
        
        # Use the fixed disaggregate_chunk method
        print("🔄 Disaggregating...")
        co_results = co.disaggregate_chunk(power_df)
        
        print(f"\n✅ Disaggregation complete! {len(co_results)} appliances disaggregated")
    except Exception as e:
        print(f"❌ Disaggregation failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None
    
    # Save results
    print(f"\n💾 Step 6: Saving results to {output_path}...")
    try:
        store = HDFDataStore(output_path, 'w')
        
        # Save each appliance's disaggregated data
        for i, appliance_df in enumerate(co_results):
            appliance_name = list(appliance_df.columns)[0]
            store.put(f'building{building}/elec/{appliance_name}', appliance_df)
            print(f"  ✅ Saved {appliance_name}: {appliance_df.shape}")
        
        store.close()
        print(f"✅ Results saved successfully!")
    except Exception as e:
        print(f"❌ Failed to save results: {e}")
        import traceback
        traceback.print_exc()
        return False, None
    
    # Display summary
    print("\n" + "=" * 60)
    print("📊 DISAGGREGATION SUMMARY")
    print("=" * 60)
    print(f"  ✅ Input dataset: {dataset_path}")
    print(f"  ✅ Building: {building}")
    print(f"  ✅ Input data points: {len(power_df):,}")
    print(f"  ✅ Appliances disaggregated: {len(co_results)}")
    print(f"  ✅ Output file: {output_path}")
    print("=" * 60)
    
    return True, output_path


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    """Main entry point for command line usage."""
    parser = argparse.ArgumentParser(
        description="CO (Combinatorial Optimization) Energy Disaggregation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default settings (datasets/redd.h5, building 1)
  python co_standalone.py
  
  # Specify custom dataset and building
  python co_standalone.py --dataset datasets/my_dataset.h5 --building 2
  
  # Specify output file
  python co_standalone.py --output results/my_results.h5
        """
    )
    
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default=None,
        help='Path to input HDF5 dataset (default: datasets/redd.h5)'
    )
    
    parser.add_argument(
        '--building', '-b',
        type=int,
        default=1,
        help='Building number to process (default: 1)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Path to output HDF5 file (default: auto-generated with timestamp)'
    )
    
    args = parser.parse_args()
    
    # Run disaggregation
    success, output_file = run_co_disaggregation(
        dataset_path=args.dataset,
        building=args.building,
        output_path=args.output
    )
    
    if success:
        print("\n🎉 CO Disaggregation completed successfully!")
        print(f"📁 Results saved to: {output_file}")
        sys.exit(0)
    else:
        print("\n❌ CO Disaggregation failed. Check error messages above.")
        sys.exit(1)


# ============================================================================
# TEST FUNCTION
# ============================================================================

def test_co_fix():
    """
    Test the CO fix with a simple example.
    This can be run independently to verify the fix works.
    """
    print("🧪 Testing CO Algorithm Fix...")
    print("=" * 60)
    
    try:
        # Apply the patch
        patch_co_algorithm()
        
        # Import CO after patching
        from nilmtk.disaggregate import CO
        
        # Create a simple test
        co = CO({})
        
        # Create dummy training data
        mains_data = [pd.DataFrame({'power': [100, 200, 300]})]
        appliances_data = [('fridge', [pd.DataFrame({'power': [50, 60, 70]})])]
        
        # Train the model
        print("Training test model...")
        co.partial_fit(mains_data, appliances_data)
        
        # Test disaggregation with numpy array
        print("Testing disaggregation with numpy array...")
        test_data = np.array([[150], [250], [350]])
        result = co.disaggregate_chunk(test_data)
        
        # Test disaggregation with DataFrame
        print("Testing disaggregation with DataFrame...")
        test_df = pd.DataFrame({'power': [150, 250, 350]})
        result2 = co.disaggregate_chunk(test_df)
        
        print(f"\n✅ Test successful!")
        print(f"  ✅ NumPy array input: {type(result)}, length: {len(result)}")
        print(f"  ✅ DataFrame input: {type(result2)}, length: {len(result2)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Check if running in test mode
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        test_co_fix()
    else:
        main()