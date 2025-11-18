# LoadDisag: Non-Intrusive Load Monitoring Research Platform

## Overview
This repository contains open-source research code from **Inergy** ([https://inergytek.com/](https://inergytek.com/)) for implementing **Non-Intrusive Load Monitoring (NILM)** — also known as energy disaggregation. NILM estimates the energy consumption of individual appliances from aggregate (whole-house) power meter readings, enabling itemized energy bills without installing multiple sensors.

This codebase implements multiple state-of-the-art disaggregation algorithms with proprietary enhancements, focusing on production-ready implementations with memory optimization, error handling, and comprehensive evaluation metrics.

## Project Status
**This is the first version (v1.0)** of the project. It represents our initial research implementation and serves as a foundation for future development. The codebase is functional and ready for technical evaluation, but significant enhancements are planned for production deployment.

## Acknowledgments & Credits
This project builds upon the excellent work of the **NILMTK (Non-Intrusive Load Monitoring Toolkit)** project. We have forked and adapted implementations from [NILMTK](https://github.com/nilmtk/nilmtk) with proprietary modifications to meet our specific requirements.

**Credit to NILMTK:**
- Original NILMTK repository: https://github.com/nilmtk/nilmtk
- NILMTK is an open-source toolkit designed to enable reproducible comparison of energy disaggregation algorithms
- We use NILMTK's core data structures, dataset parsers, and baseline algorithms as a foundation
- Our modifications include bug fixes, memory optimizations, enhanced evaluation metrics, and production-oriented improvements

**Key NILMTK Publications:**
1. Batra, N., et al. "NILMTK: An Open Source Toolkit for Non-intrusive Load Monitoring." ACM e-Energy, 2014.
2. Kelly, J., et al. "Demo Abstract: NILMTK v0.2: A Non-intrusive Load Monitoring Toolkit for Large Scale Data Sets." BuildSys, 2014.

## Technical Architecture
### Core Components
1. **Combinatorial Optimization (CO) Algorithm** (`src/co_disaggregation.py`)
   - Implements the CO disaggregation algorithm with a critical bug fix for data type handling
   - Includes complete training and disaggregation pipeline
   - Handles both DataFrame and numpy array inputs
   - Standalone implementation with all dependencies
2. **Factorial Hidden Markov Model (FHMM) Algorithm** (`src/fhmm_disaggregation.py`)
   - Full dataset chunked processing for memory efficiency
   - Comprehensive evaluation metrics (MAE, RMSE, F1-score, accuracy, precision, recall)
   - Intelligent data cleaning and preprocessing
   - Energy conservation validation
   - Per-appliance train/test splitting
   - Memory-optimized for large datasets
3. **Dataset Reduction Strategies** (`src/dataset_reduction_strategies.py`)
   - Temporal downsampling (maintains NILMTK compatibility)
   - Stratified appliance sampling (different rates per appliance type)
   - Power-event based sampling (preserves high-power events)
   - Building-specific filtering options
4. **Dataset Preparation** (`scripts/prepare_dataset.py`)
   - Automated dataset preprocessing pipeline
   - REDD dataset compatibility

### Key Technical Features
- **Memory Optimization**: Chunked processing, efficient data types, adaptive memory management
- **Robust Data Handling**: Intelligent null value filling, outlier detection, energy conservation validation
- **Comprehensive Evaluation**: Multiple metrics (classification and regression), visualization tools
- **Production-Ready Code**: Error handling, logging, resource monitoring
- **NILMTK Compatibility**: Works with standard NILMTK datasets (REDD, etc.)

## Installation
### Prerequisites
- Python 3.11
- pip or uv package manager

### Dependencies
```bash
pip install -r requirements.txt
```
Key dependencies:
- `nilmtk` (from GitHub: `git+https://github.com/nilmtk/nilmtk.git`)
- `pandas>=2.0.0,<3.0.0`
- `numpy>=1.21.0,<2.0.0`
- `scikit-learn>=1.1.0,<2.0.0`
- `h5py>=3.7.0,<4.0.0`
- `tables>=3.7.0,<4.0.0`
- `matplotlib>=3.5.0,<4.0.0`
- `scipy>=1.9.0,<2.0.0`

## Usage
### 1. Prepare Dataset
```bash
python scripts/prepare_dataset.py
```
This creates a reduced dataset from the original REDD dataset using temporal downsampling.
### 2. Run CO Disaggregation
```bash
python src/co_disaggregation.py --dataset datasets/redd.h5 --building 1 --output results.h5
```
### 3. Run FHMM Disaggregation
```bash
python src/fhmm_disaggregation.py
```
This will:
- Load the prepared dataset
- Train the FHMM model with full dataset chunked processing
- Run disaggregation on test data
- Generate comprehensive evaluation metrics and visualizations

## Project Structure
```
LoadDisag/
├── src/
│   ├── co_disaggregation.py          # CO algorithm implementation
│   ├── fhmm_disaggregation.py        # FHMM algorithm implementation
│   ├── dataset_reduction_strategies.py  # Dataset preprocessing strategies
│   └── __init__.py
├── scripts/
│   └── prepare_dataset.py            # Dataset preparation script
├── requirements.txt                  # Python dependencies
└── README.md                          # This file
```

## Evaluation Metrics
The implementation includes comprehensive evaluation metrics:
- **Classification Metrics**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- **Regression Metrics**: MAE (Mean Absolute Error), MSE, RMSE (Root Mean Squared Error)
- **Energy Metrics**: Total energy estimation, energy error percentage
- **Statistical Analysis**: Mean, standard deviation, on/off percentage

## Next Steps & Roadmap
This is the first version of the project. Planned next steps include:
### 1. Cloud Platform Development
- Creating a cloud-based platform to connect with smart energy devices
- Real-time data ingestion and processing pipelines
- Scalable API architecture for multiple device types
- Integration with Inergy's existing hardware ecosystem
### 2. Model Refinement
- Refining models beyond public datasets with real device data
- Transfer learning from public datasets (REDD, UK-DALE) to real-world deployments
- Domain adaptation techniques for different building types and regions
- Continuous learning capabilities for model improvement
### 3. Edge Computing Models
- Optimized models for edge computing on critical operation forward bases
- Lightweight model architectures for resource-constrained devices
- Real-time inference capabilities
- Offline operation support for remote deployments
### 4. Enterprise Production-Grade Software
- Enterprise-level software quality and resiliency
- Comprehensive testing suites (unit, integration, end-to-end)
- Production monitoring and alerting systems
- CI/CD pipelines for automated deployment
- Documentation and developer tooling
- Security hardening and compliance (data privacy, encryption)

## Technical Due Diligence Notes
For investors and technical ML experts conducting due diligence:
### Algorithm Implementations
- **CO Algorithm**: Includes proprietary bug fix for data type handling issues in original NILMTK implementation
- **FHMM Algorithm**: Enhanced with chunked processing, intelligent data cleaning, and comprehensive evaluation
- Both algorithms are production-oriented with error handling and resource management
### Code Quality
- Modular architecture with clear separation of concerns
- Comprehensive documentation and inline comments
- Memory-efficient processing suitable for large datasets
- Error handling and validation throughout
### Research Foundation
- Built on peer-reviewed NILMTK framework
- Standard evaluation metrics (compatible with NILM research community)
- Reproducible experiments with configurable parameters
### Scalability Considerations
- Current implementation optimized for single-building analysis
- Chunked processing enables memory-efficient scaling
- Architecture designed for future cloud deployment
### Known Limitations (v1.0)
- Currently tested primarily on REDD dataset
- Requires labeled training data for supervised learning
- Performance may vary across different building types and appliance mixes
- Real-time inference capabilities to be enhanced in future versions

## Contributing
This is a research codebase from Inergy. For inquiries about contributions or collaboration, please contact the development team.

---
**Note**: This codebase represents early-stage research and development. While functional and suitable for technical evaluation, it is not yet production-ready for enterprise deployment. Future versions will address the roadmap items outlined above.