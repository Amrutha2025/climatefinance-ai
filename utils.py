#!/usr/bin/env python3
"""
ClimateFinance AI - Utility Functions
Common utility functions and decorators
"""

import logging
import asyncio
import functools
import hashlib
import json
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Union
import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import redis
from dataclasses import dataclass
import inspect


# Configure logging
def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration"""
    try:
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        
        handlers = [logging.StreamHandler()]
        if log_file:
            handlers.append(logging.FileHandler(log_file))
        
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format=log_format,
            handlers=handlers
        )
        
        # Set specific logger levels
        logging.getLogger("aiohttp").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        
    except Exception as e:
        print(f"Error setting up logging: {e}")


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML or JSON file"""
    try:
        config_file = Path(config_path)
        
        if not config_file.exists():
            # Create default config
            default_config = {
                "server": {
                    "host": "0.0.0.0",
                    "port": 8000
                },
                "database": {
                    "url": "sqlite:///climate_finance.db"
                },
                "redis": {
                    "host": "localhost",
                    "port": 6379,
                    "db": 0
                },
                "logging": {
                    "level": "INFO",
                    "file": "climate_finance.log"
                },
                "apis": {
                    "rate_limit": 100,
                    "timeout": 30
                }
            }
            
            with open(config_file, 'w') as f:
                yaml.dump(default_config, f, default_flow_style=False)
            
            return default_config
        
        with open(config_file, 'r') as f:
            if config_file.suffix.lower() == '.yaml' or config_file.suffix.lower() == '.yml':
                return yaml.safe_load(f)
            elif config_file.suffix.lower() == '.json':
                return json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {config_file.suffix}")
                
    except Exception as e:
        logging.error(f"Error loading config: {e}")
        return {}


def cache_result(ttl: int = 300, max_size: int = 1000):
    """
    Decorator to cache function results with TTL
    
    Args:
        ttl: Time to live in seconds
        max_size: Maximum number of cached items
    """
    def decorator(func: Callable) -> Callable:
        cache = {}
        cache_timestamps = {}
        
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            # Create cache key
            key_data = {
                'args': args,
                'kwargs': kwargs,
                'func_name': func.__name__
            }
            cache_key = hashlib.md5(
                json.dumps(key_data, sort_keys=True, default=str).encode()
            ).hexdigest()
            
            current_time = time.time()
            
            # Check if cache is valid
            if (cache_key in cache and 
                cache_key in cache_timestamps and 
                current_time - cache_timestamps[cache_key] < ttl):
                return cache[cache_key]
            
            # Execute function and cache result
            if inspect.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            
            # Manage cache size
            if len(cache) >= max_size:
                # Remove oldest entry
                oldest_key = min(cache_timestamps.keys(), 
                               key=lambda k: cache_timestamps[k])
                del cache[oldest_key]
                del cache_timestamps[oldest_key]
            
            cache[cache_key] = result
            cache_timestamps[cache_key] = current_time
            
            return result
        
        return wrapper
    return decorator


def rate_limit(calls_per_minute: int = 60):
    """
    Decorator to rate limit function calls
    
    Args:
        calls_per_minute: Maximum number of calls per minute
    """
    def decorator(func: Callable) -> Callable:
        call_times = []
        
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            current_time = time.time()
            
            # Remove calls older than 1 minute
            call_times[:] = [t for t in call_times if current_time - t < 60]
            
            # Check if rate limit exceeded
            if len(call_times) >= calls_per_minute:
                sleep_time = 60 - (current_time - call_times[0])
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
            
            call_times.append(current_time)
            
            if inspect.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            else:
                return func(*args, **kwargs)
        
        return wrapper
    return decorator


def retry_async(max_retries: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """
    Decorator to retry async functions on failure
    
    Args:
        max_retries: Maximum number of retry attempts
        delay: Initial delay between retries in seconds
        backoff: Multiplier for delay after each retry
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            current_delay = delay
            
            for attempt in range(max_retries + 1):
                try:
                    if inspect.iscoroutinefunction(func):
                        return await func(*args, **kwargs)
                    else:
                        return func(*args, **kwargs)
                        
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries:
                        logging.warning(
                            f"Attempt {attempt + 1} failed for {func.__name__}: {e}. "
                            f"Retrying in {current_delay:.2f} seconds..."
                        )
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        logging.error(
                            f"All {max_retries + 1} attempts failed for {func.__name__}: {e}"
                        )
            
            raise last_exception
        
        return wrapper
    return decorator


def validate_data(required_fields: List[str], optional_fields: List[str] = None):
    """
    Decorator to validate input data
    
    Args:
        required_fields: List of required field names
        optional_fields: List of optional field names
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            # Assume first argument is data dict or first kwarg is 'data'
            data = None
            if args and isinstance(args[0], dict):
                data = args[0]
            elif 'data' in kwargs:
                data = kwargs['data']
            
            if data is None:
                raise ValueError("No data provided for validation")
            
            # Check required fields
            missing_fields = [field for field in required_fields if field not in data]
            if missing_fields:
                raise ValueError(f"Missing required fields: {missing_fields}")
            
            # Check data types and values
            for field in required_fields + (optional_fields or []):
                if field in data:
                    value = data[field]
                    
                    # Basic type validation
                    if field.endswith('_score') or field.endswith('_risk'):
                        if not isinstance(value, (int, float)) or not (0 <= value <= 100):
                            raise ValueError(f"Field {field} must be a number between 0 and 100")
                    
                    elif field.endswith('_date') or field.endswith('_time'):
                        if isinstance(value, str):
                            try:
                                datetime.fromisoformat(value.replace('Z', '+00:00'))
                            except ValueError:
                                raise ValueError(f"Field {field} must be a valid datetime string")
                    
                    elif field.endswith('_ratio') or field.endswith('_rate'):
                        if not isinstance(value, (int, float)) or not (0 <= value <= 1):
                            raise ValueError(f"Field {field} must be a number between 0 and 1")
            
            if inspect.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            else:
                return func(*args, **kwargs)
        
        return wrapper
    return decorator


@dataclass
class DataQualityMetrics:
    """Data quality metrics structure"""
    total_records: int
    missing_values: Dict[str, int]
    duplicate_records: int
    data_types: Dict[str, str]
    quality_score: float
    outliers: Dict[str, int]
    validation_errors: List[str]


def assess_data_quality(data: pd.DataFrame, 
                       required_columns: List[str] = None) -> DataQualityMetrics:
    """
    Assess data quality metrics
    
    Args:
        data: DataFrame to assess
        required_columns: List of required column names
        
    Returns:
        DataQualityMetrics object
    """
    try:
        total_records = len(data)
        
        # Check required columns
        missing_columns = []
        if required_columns:
            missing_columns = [col for col in required_columns if col not in data.columns]
        
        # Missing values
        missing_values = data.isnull().sum().to_dict()
        
        # Duplicate records
        duplicate_records = data.duplicated().sum()
        
        # Data types
        data_types = data.dtypes.astype(str).to_dict()
        
        # Outliers (using IQR method)
        outliers = {}
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers[col] = ((data[col] < lower_bound) | (data[col] > upper_bound)).sum()
        
        # Calculate quality score
        total_cells = total_records * len(data.columns)
        missing_cells = data.isnull().sum().sum()
        completeness = (1 - missing_cells / total_cells) * 100 if total_cells > 0 else 0
        
        duplicate_penalty = (duplicate_records / total_records) * 20 if total_records > 0 else 0
        missing_columns_penalty = len(missing_columns) * 10
        
        quality_score = max(0, completeness - duplicate_penalty - missing_columns_penalty)
        
        # Validation errors
        validation_errors = []
        if missing_columns:
            validation_errors.append(f"Missing required columns: {missing_columns}")
        
        return DataQualityMetrics(
            total_records=total_records,
            missing_values=missing_values,
            duplicate_records=duplicate_records,
            data_types=data_types,
            quality_score=quality_score,
            outliers=outliers,
            validation_errors=validation_errors
        )
        
    except Exception as e:
        logging.error(f"Error assessing data quality: {e}")
        raise


def normalize_data(data: pd.DataFrame, 
                  method: str = "minmax",
                  feature_range: tuple = (0, 1)) -> pd.DataFrame:
    """
    Normalize numerical data
    
    Args:
        data: DataFrame to normalize
        method: Normalization method ('minmax', 'zscore', 'robust')
        feature_range: Range for minmax scaling
        
    Returns:
        Normalized DataFrame
    """
    try:
        from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
        
        normalized_data = data.copy()
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_columns) == 0:
            return normalized_data
        
        if method == "minmax":
            scaler = MinMaxScaler(feature_range=feature_range)
        elif method == "zscore":
            scaler = StandardScaler()
        elif method == "robust":
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unsupported normalization method: {method}")
        
        normalized_data[numeric_columns] = scaler.fit_transform(data[numeric_columns])
        
        return normalized_data
        
    except Exception as e:
        logging.error(f"Error normalizing data: {e}")
        raise


def handle_missing_values(data: pd.DataFrame, 
                         strategy: str = "mean",
                         fill_value: Any = None) -> pd.DataFrame:
    """
    Handle missing values in DataFrame
    
    Args:
        data: DataFrame with missing values
        strategy: Strategy for handling missing values
        fill_value: Custom fill value for 'constant' strategy
        
    Returns:
        DataFrame with handled missing values
    """
    try:
        filled_data = data.copy()
        
        if strategy == "mean":
            filled_data = filled_data.fillna(filled_data.mean())
        elif strategy == "median":
            filled_data = filled_data.fillna(filled_data.median())
        elif strategy == "mode":
            filled_data = filled_data.fillna(filled_data.mode().iloc[0])
        elif strategy == "forward":
            filled_data = filled_data.fillna(method='ffill')
        elif strategy == "backward":
            filled_data = filled_data.fillna(method='bfill')
        elif strategy == "constant":
            filled_data = filled_data.fillna(fill_value)
        elif strategy == "drop":
            filled_data = filled_data.dropna()
        else:
            raise ValueError(f"Unsupported missing value strategy: {strategy}")
        
        return filled_data
        
    except Exception as e:
        logging.error(f"Error handling missing values: {e}")
        raise


def create_time_series_features(data: pd.DataFrame, 
                               date_column: str,
                               target_column: str) -> pd.DataFrame:
    """
    Create time series features from data
    
    Args:
        data: DataFrame with time series data
        date_column: Name of date column
        target_column: Name of target column
        
    Returns:
        DataFrame with time series features
    """
    try:
        feature_data = data.copy()
        
        # Ensure date column is datetime
        feature_data[date_column] = pd.to_datetime(feature_data[date_column])
        feature_data = feature_data.sort_values(date_column)
        
        # Lag features
        for lag in [1, 7, 30]:
            feature_data[f'{target_column}_lag_{lag}'] = feature_data[target_column].shift(lag)
        
        # Rolling statistics
        for window in [7, 30]:
            feature_data[f'{target_column}_rolling_mean_{window}'] = (
                feature_data[target_column].rolling(window=window).mean()
            )
            feature_data[f'{target_column}_rolling_std_{window}'] = (
                feature_data[target_column].rolling(window=window).std()
            )
        
        # Date-based features
        feature_data['year'] = feature_data[date_column].dt.year
        feature_data['month'] = feature_data[date_column].dt.month
        feature_data['day_of_week'] = feature_data[date_column].dt.dayofweek
        feature_data['quarter'] = feature_data[date_column].dt.quarter
        
        # Seasonal features
        feature_data['month_sin'] = np.sin(2 * np.pi * feature_data['month'] / 12)
        feature_data['month_cos'] = np.cos(2 * np.pi * feature_data['month'] / 12)
        
        return feature_data
        
    except Exception as e:
        logging.error(f"Error creating time series features: {e}")
        raise


def calculate_correlation_matrix(data: pd.DataFrame, 
                               method: str = "pearson") -> pd.DataFrame:
    """
    Calculate correlation matrix for numerical columns
    
    Args:
        data: DataFrame to analyze
        method: Correlation method ('pearson', 'spearman', 'kendall')
        
    Returns:
        Correlation matrix
    """
    try:
        numeric_data = data.select_dtypes(include=[np.number])
        
        if numeric_data.empty:
            return pd.DataFrame()
        
        correlation_matrix = numeric_data.corr(method=method)
        
        return correlation_matrix
        
    except Exception as e:
        logging.error(f"Error calculating correlation matrix: {e}")
        raise


def detect_outliers(data: pd.DataFrame, 
                   method: str = "iqr",
                   threshold: float = 1.5) -> Dict[str, List[int]]:
    """
    Detect outliers in numerical data
    
    Args:
        data: DataFrame to analyze
        method: Outlier detection method ('iqr', 'zscore', 'isolation_forest')
        threshold: Threshold for outlier detection
        
    Returns:
        Dictionary mapping column names to lists of outlier indices
    """
    try:
        outliers = {}
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if method == "iqr":
                Q1 = data[col].quantile(0.25)
                Q3 = data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outlier_indices = data[(data[col] < lower_bound) | (data[col] > upper_bound)].index.tolist()
            
            elif method == "zscore":
                z_scores = np.abs((data[col] - data[col].mean()) / data[col].std())
                outlier_indices = data[z_scores > threshold].index.tolist()
            
            elif method == "isolation_forest":
                from sklearn.ensemble import IsolationForest
                
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                outlier_labels = iso_forest.fit_predict(data[[col]])
                outlier_indices = data[outlier_labels == -1].index.tolist()
            
            else:
                raise ValueError(f"Unsupported outlier detection method: {method}")
            
            if outlier_indices:
                outliers[col] = outlier_indices
        
        return outliers
        
    except Exception as e:
        logging.error(f"Error detecting outliers: {e}")
        raise


def format_currency(amount: float, currency: str = "USD") -> str:
    """Format amount as currency string"""
    try:
        if currency == "USD":
            return f"${amount:,.2f}"
        elif currency == "EUR":
            return f"€{amount:,.2f}"
        elif currency == "GBP":
            return f"£{amount:,.2f}"
        else:
            return f"{amount:,.2f} {currency}"
    except Exception as e:
        logging.error(f"Error formatting currency: {e}")
        return f"{amount}"


def format_percentage(value: float, decimal_places: int = 2) -> str:
    """Format value as percentage string"""
    try:
        return f"{value:.{decimal_places}%}"
    except Exception as e:
        logging.error(f"Error formatting percentage: {e}")
        return f"{value}%"


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers with default value for division by zero"""
    try:
        if denominator == 0:
            return default
        return numerator / denominator
    except Exception as e:
        logging.error(f"Error in safe division: {e}")
        return default


def exponential_smoothing(data: pd.Series, alpha: float = 0.3) -> pd.Series:
    """
    Apply exponential smoothing to time series data
    
    Args:
        data: Time series data
        alpha: Smoothing factor (0 < alpha < 1)
        
    Returns:
        Smoothed time series
    """
    try:
        smoothed_data = data.copy()
        for i in range(1, len(data)):
            smoothed_data.iloc[i] = (alpha * data.iloc[i] + 
                                   (1 - alpha) * smoothed_data.iloc[i-1])
        return smoothed_data
    except Exception as e:
        logging.error(f"Error applying exponential smoothing: {e}")
        raise


class PerformanceMonitor:
    """Monitor performance of functions and methods"""
    
    def __init__(self):
        self.metrics = {}
    
    def __call__(self, func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            
            try:
                if inspect.iscoroutinefunction(func):
                    result = await func(*args, **kwargs)
                else:
                    result = func(*args, **kwargs)
                
                execution_time = time.time() - start_time
                
                # Record metrics
                func_name = func.__name__
                if func_name not in self.metrics:
                    self.metrics[func_name] = {
                        'call_count': 0,
                        'total_time': 0,
                        'avg_time': 0,
                        'min_time': float('inf'),
                        'max_time': 0
                    }
                
                metrics = self.metrics[func_name]
                metrics['call_count'] += 1
                metrics['total_time'] += execution_time
                metrics['avg_time'] = metrics['total_time'] / metrics['call_count']
                metrics['min_time'] = min(metrics['min_time'], execution_time)
                metrics['max_time'] = max(metrics['max_time'], execution_time)
                
                return result
                
            except Exception as e:
                execution_time = time.time() - start_time
                logging.error(f"Function {func.__name__} failed after {execution_time:.2f}s: {e}")
                raise
        
        return wrapper
    
    def get_metrics(self) -> Dict[str, Dict[str, float]]:
        """Get performance metrics"""
        return self.metrics.copy()
    
    def reset_metrics(self):
        """Reset all metrics"""
        self.metrics.clear()


# Global performance monitor instance
performance_monitor = PerformanceMonitor()


def monitor_performance(func: Callable) -> Callable:
    """Decorator to monitor function performance"""
    return performance_monitor(func)


# Utility functions for data validation
def validate_coordinates(latitude: float, longitude: float) -> bool:
    """Validate geographic coordinates"""
    return -90 <= latitude <= 90 and -180 <= longitude <= 180


def validate_date_range(start_date: datetime, end_date: datetime) -> bool:
    """Validate date range"""
    return start_date < end_date and start_date >= datetime(1900, 1, 1)


def validate_risk_score(score: float) -> bool:
    """Validate risk score is within valid range"""
    return 0 <= score <= 100


def validate_email(email: str) -> bool:
    """Basic email validation"""
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None


# Error handling utilities
class ClimateFinanceError(Exception):
    """Base exception for ClimateFinance AI"""
    pass


class DataValidationError(ClimateFinanceError):
    """Raised when data validation fails"""
    pass


class ModelPredictionError(ClimateFinanceError):
    """Raised when model prediction fails"""
    pass


class APIIntegrationError(ClimateFinanceError):
    """Raised when API integration fails"""
    pass


class RiskCalculationError(ClimateFinanceError):
    """Raised when risk calculation fails"""
    pass
