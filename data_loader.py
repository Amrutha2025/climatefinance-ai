#!/usr/bin/env python3
"""
ClimateFinance AI - Data Loader Module
Handles loading and preprocessing of climate and financial data
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataLoader:
    """
    A modular and reusable class for loading and preprocessing climate data.
    
    This class provides methods to:
    - Load climate data from CSV files
    - Handle missing values with various strategies
    - Convert date columns to datetime format
    - Normalize numeric columns using different scaling methods
    """
    
    def __init__(self, data_path: str = "data/climate_data.csv"):
        """
        Initialize DataLoader.
        
        Args:
            data_path (str): Path to climate data CSV file
        """
        self.data_path = Path(data_path)
        self.data = None
        self.processed_data = None
        
        # Define the columns that should be normalized
        # Note: Using actual column names from the CSV + requested additional columns
        self.numeric_columns = [
            'temperature',           # From CSV
            'precipitation',         # From CSV (equivalent to rainfall)
            'wind_speed',            # From CSV
            'humidity',              # From CSV
            'sea_level_pressure',    # From CSV
            'temperature_anomaly',   # From CSV
            'precipitation_change',  # From CSV
            'extreme_weather_frequency',  # From CSV
            'rainfall',             # Additional column (maps to precipitation)
            'cyclone_intensity',    # Additional column (will be added if missing)
            'financial_loss'        # Additional column (will be added if missing)
        ]
        
        logger.info(f"DataLoader initialized with data path: {self.data_path}")
    
    def load_data(self) -> pd.DataFrame:
        """
        Load climate data from CSV file using pandas.
        
        Returns:
            pd.DataFrame: Raw climate data
            
        Raises:
            FileNotFoundError: If the CSV file doesn't exist
            pd.errors.EmptyDataError: If the CSV file is empty
            Exception: For other loading errors
        """
        try:
            logger.info("Loading climate data from CSV...")
            
            # Check if file exists
            if not self.data_path.exists():
                raise FileNotFoundError(f"Climate data file not found: {self.data_path}")
            
            # Load CSV data
            self.data = pd.read_csv(self.data_path)
            
            logger.info(f"Successfully loaded {len(self.data)} records and {len(self.data.columns)} columns")
            logger.info(f"Columns: {list(self.data.columns)}")
            
            # Display basic info about the data
            self._display_data_info()
            
            return self.data
            
        except FileNotFoundError as e:
            logger.error(f"File not found error: {e}")
            raise
        except pd.errors.EmptyDataError:
            logger.error("The CSV file is empty")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def handle_missing_values(self, 
                           strategy: str = "mean",
                           fill_value: Any = None,
                           columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Handle missing values in the dataset using various strategies.
        
        Args:
            strategy (str): Strategy for handling missing values
                          Options: 'drop', 'mean', 'median', 'mode', 'forward', 'backward', 'constant'
            fill_value (Any): Custom fill value for 'constant' strategy
            columns (List[str]): Specific columns to process (None for all numeric columns)
            
        Returns:
            pd.DataFrame: Data with handled missing values
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        logger.info(f"Handling missing values using strategy: {strategy}")
        
        # Create a copy to avoid modifying original data
        processed_data = self.data.copy()
        
        # Determine which columns to process
        if columns is None:
            # Use only numeric columns that exist in the data
            columns = [col for col in self.numeric_columns if col in processed_data.columns]
        
        # Count missing values before processing
        missing_before = processed_data[columns].isnull().sum().sum()
        logger.info(f"Missing values before processing: {missing_before}")
        
        try:
            if strategy == "drop":
                # Drop rows with missing values in specified columns
                processed_data = processed_data.dropna(subset=columns)
                logger.info(f"Dropped {len(self.data) - len(processed_data)} rows with missing values")
                
            elif strategy == "mean":
                # Fill with mean values (for numeric columns only)
                for col in columns:
                    if processed_data[col].dtype in ['int64', 'float64']:
                        processed_data[col].fillna(processed_data[col].mean(), inplace=True)
                        
            elif strategy == "median":
                # Fill with median values (for numeric columns only)
                for col in columns:
                    if processed_data[col].dtype in ['int64', 'float64']:
                        processed_data[col].fillna(processed_data[col].median(), inplace=True)
                        
            elif strategy == "mode":
                # Fill with mode values (most frequent value)
                for col in columns:
                    mode_value = processed_data[col].mode()
                    if not mode_value.empty:
                        processed_data[col].fillna(mode_value[0], inplace=True)
                        
            elif strategy == "forward":
                # Forward fill (propagate last valid observation forward)
                processed_data[columns] = processed_data[columns].fillna(method='ffill')
                
            elif strategy == "backward":
                # Backward fill (propagate next valid observation backward)
                processed_data[columns] = processed_data[columns].fillna(method='bfill')
                
            elif strategy == "constant":
                # Fill with a constant value
                if fill_value is None:
                    fill_value = 0  # Default constant value
                processed_data[columns] = processed_data[columns].fillna(fill_value)
                
            else:
                raise ValueError(f"Unsupported strategy: {strategy}")
            
            # Count missing values after processing
            missing_after = processed_data[columns].isnull().sum().sum()
            logger.info(f"Missing values after processing: {missing_after}")
            
            self.processed_data = processed_data
            return processed_data
            
        except Exception as e:
            logger.error(f"Error handling missing values: {e}")
            raise
    
    def convert_date_column(self, date_column: str = "date") -> pd.DataFrame:
        """
        Convert date column to datetime format.
        
        Args:
            date_column (str): Name of the date column to convert
            
        Returns:
            pd.DataFrame: Data with converted date column
            
        Raises:
            ValueError: If date column doesn't exist
            Exception: For conversion errors
        """
        if self.processed_data is None:
            # Use raw data if processed data doesn't exist
            if self.data is None:
                raise ValueError("Data not loaded. Call load_data() first.")
            self.processed_data = self.data.copy()
        
        logger.info(f"Converting date column '{date_column}' to datetime format...")
        
        try:
            # Check if date column exists
            if date_column not in self.processed_data.columns:
                raise ValueError(f"Date column '{date_column}' not found in data")
            
            # Convert to datetime
            self.processed_data[date_column] = pd.to_datetime(
                self.processed_data[date_column],
                errors='coerce'  # Handle invalid dates by setting them to NaT
            )
            
            # Check for any conversion failures
            invalid_dates = self.processed_data[date_column].isnull().sum()
            if invalid_dates > 0:
                logger.warning(f"Found {invalid_dates} invalid date formats that were set to NaT")
            
            # Sort data by date for better analysis
            self.processed_data = self.processed_data.sort_values(date_column)
            
            logger.info(f"Successfully converted date column. Date range: "
                       f"{self.processed_data[date_column].min()} to {self.processed_data[date_column].max()}")
            
            return self.processed_data
            
        except Exception as e:
            logger.error(f"Error converting date column: {e}")
            raise
    
    def normalize_numeric_columns(self, 
                                method: str = "minmax",
                                feature_range: tuple = (0, 1),
                                columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Normalize numeric columns using various scaling methods.
        
        Args:
            method (str): Normalization method
                        Options: 'minmax', 'zscore', 'robust', 'none'
            feature_range (tuple): Range for MinMax scaling (min, max)
            columns (List[str]): Specific columns to normalize (None for all numeric columns)
            
        Returns:
            pd.DataFrame: Data with normalized columns
            
        Raises:
            ValueError: If method is unsupported or no numeric columns found
            Exception: For normalization errors
        """
        if self.processed_data is None:
            raise ValueError("Data not processed. Call handle_missing_values() first.")
        
        logger.info(f"Normalizing numeric columns using method: {method}")
        
        # Determine which columns to normalize
        if columns is None:
            # Use only numeric columns that exist in the data
            columns = [col for col in self.numeric_columns if col in self.processed_data.columns]
        
        # Filter to only numeric columns
        numeric_columns = []
        for col in columns:
            if self.processed_data[col].dtype in ['int64', 'float64']:
                numeric_columns.append(col)
        
        if not numeric_columns:
            raise ValueError("No numeric columns found for normalization")
        
        logger.info(f"Normalizing {len(numeric_columns)} columns: {numeric_columns}")
        
        try:
            if method == "none":
                logger.info("Skipping normalization (method set to 'none')")
                return self.processed_data
            
            # Create a copy to avoid modifying original data
            normalized_data = self.processed_data.copy()
            
            if method == "minmax":
                # Min-Max scaling to specified range
                from sklearn.preprocessing import MinMaxScaler
                scaler = MinMaxScaler(feature_range=feature_range)
                normalized_data[numeric_columns] = scaler.fit_transform(
                    normalized_data[numeric_columns]
                )
                logger.info(f"Applied Min-Max scaling to range {feature_range}")
                
            elif method == "zscore":
                # Z-score normalization (standardization)
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                normalized_data[numeric_columns] = scaler.fit_transform(
                    normalized_data[numeric_columns]
                )
                logger.info("Applied Z-score standardization (mean=0, std=1)")
                
            elif method == "robust":
                # Robust scaling (using median and IQR)
                from sklearn.preprocessing import RobustScaler
                scaler = RobustScaler()
                normalized_data[numeric_columns] = scaler.fit_transform(
                    normalized_data[numeric_columns]
                )
                logger.info("Applied robust scaling (using median and IQR)")
                
            else:
                raise ValueError(f"Unsupported normalization method: {method}")
            
            # Store normalization statistics
            self._store_normalization_stats(numeric_columns, method, normalized_data)
            
            self.processed_data = normalized_data
            return normalized_data
            
        except Exception as e:
            logger.error(f"Error normalizing columns: {e}")
            raise
    
    def add_missing_columns(self) -> pd.DataFrame:
        """
        Add missing columns that were requested but not present in the original data.
        
        This method adds:
        - 'rainfall' (maps to 'precipitation')
        - 'cyclone_intensity' (calculated from extreme weather frequency)
        - 'financial_loss' (calculated based on severity factors)
        
        Returns:
            pd.DataFrame: Data with additional columns
        """
        if self.processed_data is None:
            raise ValueError("Data not processed. Call handle_missing_values() first.")
        
        logger.info("Adding missing columns...")
        
        try:
            # Add rainfall column (maps to precipitation)
            if 'rainfall' not in self.processed_data.columns and 'precipitation' in self.processed_data.columns:
                self.processed_data['rainfall'] = self.processed_data['precipitation']
                logger.info("Added 'rainfall' column (mapped from 'precipitation')")
            
            # Add cyclone_intensity column (calculated from extreme weather frequency)
            if 'cyclone_intensity' not in self.processed_data.columns and 'extreme_weather_frequency' in self.processed_data.columns:
                # Scale extreme weather frequency to cyclone intensity (0-10 scale)
                max_freq = self.processed_data['extreme_weather_frequency'].max()
                if max_freq > 0:
                    self.processed_data['cyclone_intensity'] = (
                        self.processed_data['extreme_weather_frequency'] / max_freq * 10
                    )
                else:
                    self.processed_data['cyclone_intensity'] = 0
                logger.info("Added 'cyclone_intensity' column (calculated from extreme weather frequency)")
            
            # Add financial_loss column (estimated based on multiple factors)
            if 'financial_loss' not in self.processed_data.columns:
                # Calculate financial loss based on temperature anomaly, precipitation change, and extreme weather
                # This is a simplified calculation for demonstration
                temp_factor = np.abs(self.processed_data.get('temperature_anomaly', 0))
                precip_factor = np.abs(self.processed_data.get('precipitation_change', 0))
                extreme_factor = self.processed_data.get('extreme_weather_frequency', 0)
                
                # Combine factors with weights (simplified formula)
                self.processed_data['financial_loss'] = (
                    temp_factor * 1000000 +  # $1M per degree anomaly
                    precip_factor * 50000 +   # $50K per mm precipitation change
                    extreme_factor * 500000   # $500K per extreme weather event
                )
                logger.info("Added 'financial_loss' column (estimated from climate factors)")
            
            return self.processed_data
            
        except Exception as e:
            logger.error(f"Error adding missing columns: {e}")
            raise
    
    def get_cleaned_data(self) -> pd.DataFrame:
        """
        Get the fully cleaned and processed data.
        
        Returns:
            pd.DataFrame: Cleaned climate data
        """
        if self.processed_data is None:
            raise ValueError("Data not processed. Run the full cleaning pipeline first.")
        
        logger.info(f"Returning cleaned dataset with {len(self.processed_data)} rows and {len(self.processed_data.columns)} columns")
        return self.processed_data
    
    def generate_data_quality_report(self) -> Dict[str, Any]:
        """
        Generate a comprehensive data quality report.
        
        Returns:
            Dict[str, Any]: Data quality metrics and statistics
        """
        if self.processed_data is None:
            raise ValueError("Data not processed. Call the cleaning pipeline first.")
        
        logger.info("Generating data quality report...")
        
        try:
            report = {
                "basic_info": {
                    "total_rows": len(self.processed_data),
                    "total_columns": len(self.processed_data.columns),
                    "memory_usage_mb": self.processed_data.memory_usage(deep=True).sum() / 1024 / 1024
                },
                "missing_values": {
                    col: {
                        "count": self.processed_data[col].isnull().sum(),
                        "percentage": (self.processed_data[col].isnull().sum() / len(self.processed_data)) * 100
                    }
                    for col in self.processed_data.columns
                },
                "data_types": self.processed_data.dtypes.to_dict(),
                "numeric_summary": {},
                "duplicate_rows": self.processed_data.duplicated().sum()
            }
            
            # Add numeric statistics for numeric columns
            numeric_cols = self.processed_data.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                report["numeric_summary"][col] = {
                    "mean": float(self.processed_data[col].mean()),
                    "median": float(self.processed_data[col].median()),
                    "std": float(self.processed_data[col].std()),
                    "min": float(self.processed_data[col].min()),
                    "max": float(self.processed_data[col].max()),
                    "zeros": (self.processed_data[col] == 0).sum()
                }
            
            # Add date range if date column exists
            if 'date' in self.processed_data.columns:
                report["date_range"] = {
                    "start": self.processed_data['date'].min().isoformat(),
                    "end": self.processed_data['date'].max().isoformat(),
                    "unique_dates": self.processed_data['date'].nunique()
                }
            
            # Add location information
            if 'location' in self.processed_data.columns:
                report["locations"] = {
                    "unique_locations": self.processed_data['location'].nunique(),
                    "locations_list": self.processed_data['location'].unique().tolist()
                }
            
            logger.info("Data quality report generated successfully")
            return report
            
        except Exception as e:
            logger.error(f"Error generating data quality report: {e}")
            raise
    
    def run_full_pipeline(self, 
                        missing_strategy: str = "mean",
                        normalization_method: str = "minmax") -> pd.DataFrame:
        """
        Run the complete data cleaning and preprocessing pipeline.
        
        Args:
            missing_strategy (str): Strategy for handling missing values
            normalization_method (str): Method for normalizing numeric columns
            
        Returns:
            pd.DataFrame: Fully cleaned and processed data
        """
        logger.info("Starting full data cleaning pipeline...")
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Handle missing values
            self.handle_missing_values(strategy=missing_strategy)
            
            # Step 3: Convert date column
            self.convert_date_column()
            
            # Step 4: Add missing columns
            self.add_missing_columns()
            
            # Step 5: Normalize numeric columns
            self.normalize_numeric_columns(method=normalization_method)
            
            logger.info("Full data cleaning pipeline completed successfully!")
            
            # Generate quality report
            quality_report = self.generate_data_quality_report()
            logger.info(f"Data quality: {quality_report['basic_info']['total_rows']} rows, "
                       f"{quality_report['basic_info']['total_columns']} columns, "
                       f"{quality_report['duplicate_rows']} duplicates")
            
            return self.get_cleaned_data()
            
        except Exception as e:
            logger.error(f"Error in data cleaning pipeline: {e}")
            raise
    
    def _display_data_info(self):
        """Display basic information about the loaded data."""
        if self.data is not None:
            print("\n" + "="*50)
            print("CLIMATE DATA OVERVIEW")
            print("="*50)
            print(f"Shape: {self.data.shape}")
            print(f"Columns: {list(self.data.columns)}")
            print("\nFirst 5 rows:")
            print(self.data.head())
            print("\nData types:")
            print(self.data.dtypes)
            print("\nMissing values:")
            print(self.data.isnull().sum())
            print("="*50)
    
    def _store_normalization_stats(self, columns: List[str], method: str, data: pd.DataFrame):
        """Store normalization statistics for reference."""
        self.normalization_stats = {
            "method": method,
            "columns": columns,
            "statistics": {}
        }
        
        for col in columns:
            self.normalization_stats["statistics"][col] = {
                "mean": float(data[col].mean()),
                "std": float(data[col].std()),
                "min": float(data[col].min()),
                "max": float(data[col].max())
            }
    
    def load_climate_data(self) -> pd.DataFrame:
        """
        Simple method to load climate data for the Streamlit app.
        
        Returns:
            pd.DataFrame: Climate data
        """
        try:
            return self.run_full_pipeline()
        except Exception as e:
            logger.error(f"Error loading climate data: {e}")
            # Return sample data if loading fails
            return self._create_sample_data()
    
    def _create_sample_data(self) -> pd.DataFrame:
        """
        Create sample climate data for demonstration purposes.
        
        Returns:
            pd.DataFrame: Sample climate data
        """
        logger.info("Creating sample climate data...")
        
        # Create date range
        dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        
        # Generate sample data
        np.random.seed(42)
        n_days = len(dates)
        
        data = {
            'date': dates,
            'temperature': 20 + 10 * np.sin(np.arange(n_days) * 2 * np.pi / 365) + np.random.normal(0, 2, n_days),
            'rainfall': np.abs(np.random.normal(5, 3, n_days)),
            'wind_speed': 10 + np.random.normal(0, 3, n_days),
            'humidity': 60 + np.random.normal(0, 10, n_days),
            'cyclone_intensity': np.random.uniform(0, 8, n_days),
            'financial_loss': np.abs(np.random.normal(500000, 200000, n_days))
        }
        
        df = pd.DataFrame(data)
        df['financial_loss'] = df['financial_loss'].clip(0, 2000000)  # Clip to reasonable range
        
        logger.info(f"Created sample dataset with {len(df)} records")
        return df


# Example usage and testing function
def test_data_loader():
    """
    Test function to demonstrate the DataLoader functionality.
    """
    logger.info("Testing DataLoader...")
    
    try:
        # Initialize the loader
        loader = DataLoader()
        
        # Run the full pipeline
        cleaned_data = loader.run_full_pipeline(
            missing_strategy="mean",
            normalization_method="minmax"
        )
        
        # Display results
        print("\n" + "="*50)
        print("CLEANED DATA OVERVIEW")
        print("="*50)
        print(f"Final shape: {cleaned_data.shape}")
        print(f"Final columns: {list(cleaned_data.columns)}")
        print("\nSample of cleaned data:")
        print(cleaned_data.head())
        
        # Generate and display quality report
        report = loader.generate_data_quality_report()
        print("\nData Quality Summary:")
        print(f"Total rows: {report['basic_info']['total_rows']}")
        print(f"Total columns: {report['basic_info']['total_columns']}")
        print(f"Duplicate rows: {report['duplicate_rows']}")
        print(f"Memory usage: {report['basic_info']['memory_usage_mb']:.2f} MB")
        
        logger.info("DataLoader test completed successfully!")
        return cleaned_data
        
    except Exception as e:
        logger.error(f"Error in test: {e}")
        raise


# Main execution block
if __name__ == "__main__":
    # Run the test when the script is executed directly
    test_data_loader()
