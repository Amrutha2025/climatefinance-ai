#!/usr/bin/env python3
"""
ClimateFinance AI - Model Training Module
Handles training and evaluation of machine learning models for climate risk prediction
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import joblib
import json
from datetime import datetime

# Scikit-learn imports
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ClimateRiskModelTrainer:
    """
    A comprehensive class for training machine learning models to predict climate-related financial risks.
    
    This class provides methods to:
    - Load cleaned climate data from the data loader
    - Train RandomForestRegressor models
    - Evaluate model performance with various metrics
    - Save trained models for later use
    - Generate training reports and visualizations
    """
    
    def __init__(self, model_save_path: str = "models"):
        """
        Initialize the ClimateRiskModelTrainer.
        
        Args:
            model_save_path (str): Directory path to save trained models
        """
        self.model_save_path = Path(model_save_path)
        self.model_save_path.mkdir(exist_ok=True)
        
        # Initialize model and data containers
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        
        # Define feature columns for training
        self.feature_columns = [
            'rainfall',           # Precipitation data
            'wind_speed',         # Wind speed measurements
            'temperature',         # Temperature readings
            'cyclone_intensity'   # Cyclone intensity metrics
        ]
        
        self.target_column = 'financial_loss'
        
        # Training results storage
        self.training_results = {}
        
        logger.info(f"ClimateRiskModelTrainer initialized. Models will be saved to: {self.model_save_path}")
    
    def load_data(self) -> pd.DataFrame:
        """
        Load cleaned climate data from the data_loader module.
        
        Returns:
            pd.DataFrame: Cleaned climate data with all required columns
            
        Raises:
            ImportError: If data_loader module cannot be imported
            Exception: For data loading errors
        """
        try:
            logger.info("Loading cleaned climate data from data_loader...")
            
            # Import the data loader
            from data_loader import ClimateDataLoader
            
            # Initialize and run the full pipeline
            loader = ClimateDataLoader()
            cleaned_data = loader.run_full_pipeline(
                missing_strategy="mean",
                normalization_method="none"  # Don't normalize for training
            )
            
            logger.info(f"Successfully loaded {len(cleaned_data)} records")
            
            # Verify required columns exist
            missing_features = [col for col in self.feature_columns if col not in cleaned_data.columns]
            if missing_features:
                raise ValueError(f"Missing required feature columns: {missing_features}")
            
            if self.target_column not in cleaned_data.columns:
                raise ValueError(f"Missing target column: {self.target_column}")
            
            logger.info(f"Available features: {self.feature_columns}")
            logger.info(f"Target variable: {self.target_column}")
            
            return cleaned_data
            
        except ImportError as e:
            logger.error(f"Failed to import data_loader: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def prepare_data(self, data: pd.DataFrame, test_size: float = 0.2, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare data for training by splitting into train and test sets.
        
        Args:
            data (pd.DataFrame): Input climate data
            test_size (float): Proportion of data for testing (default: 0.2)
            random_state (int): Random seed for reproducibility
            
        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        """
        try:
            logger.info(f"Preparing data with test_size={test_size}, random_state={random_state}")
            
            # Extract features and target
            X = data[self.feature_columns].copy()
            y = data[self.target_column].copy()
            
            # Log basic statistics
            logger.info(f"Feature matrix shape: {X.shape}")
            logger.info(f"Target vector shape: {y.shape}")
            logger.info(f"Feature columns: {list(X.columns)}")
            
            # Display target variable statistics
            logger.info(f"Target variable statistics:")
            logger.info(f"  Mean: ${y.mean():,.2f}")
            logger.info(f"  Median: ${y.median():,.2f}")
            logger.info(f"  Std: ${y.std():,.2f}")
            logger.info(f"  Min: ${y.min():,.2f}")
            logger.info(f"  Max: ${y.max():,.2f}")
            
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=test_size, 
                random_state=random_state
            )
            
            # Store for later use
            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test
            
            logger.info(f"Data split completed:")
            logger.info(f"  Training set: {X_train.shape[0]} samples")
            logger.info(f"  Testing set: {X_test.shape[0]} samples")
            logger.info(f"  Training features: {X_train.shape[1]}")
            
            return X_train, X_test, y_train, y_test
            
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            raise
    
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                          n_estimators: int = 100, 
                          max_depth: Optional[int] = None,
                          min_samples_split: int = 2,
                          min_samples_leaf: int = 1,
                          random_state: int = 42) -> RandomForestRegressor:
        """
        Train a RandomForestRegressor model.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            n_estimators (int): Number of trees in the forest
            max_depth (int): Maximum depth of trees
            min_samples_split (int): Minimum samples required to split
            min_samples_leaf (int): Minimum samples required at leaf node
            random_state (int): Random seed for reproducibility
            
        Returns:
            RandomForestRegressor: Trained model
        """
        try:
            logger.info("Training RandomForestRegressor model...")
            logger.info(f"Model parameters:")
            logger.info(f"  n_estimators: {n_estimators}")
            logger.info(f"  max_depth: {max_depth}")
            logger.info(f"  min_samples_split: {min_samples_split}")
            logger.info(f"  min_samples_leaf: {min_samples_leaf}")
            logger.info(f"  random_state: {random_state}")
            
            # Initialize the model
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=-1  # Use all available cores
            )
            
            # Train the model
            start_time = datetime.now()
            self.model.fit(X_train, y_train)
            training_time = (datetime.now() - start_time).total_seconds()
            
            logger.info(f"Model training completed in {training_time:.2f} seconds")
            
            # Log model information
            logger.info(f"Model details:")
            logger.info(f"  Number of features: {self.model.n_features_in_}")
            logger.info(f"  Number of trees: {self.model.n_estimators}")
            logger.info(f"  Max depth: {self.model.max_depth}")
            logger.info(f"  Feature importances available: {hasattr(self.model, 'feature_importances_')}")
            
            return self.model
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            raise
    
    def evaluate_model(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluate the trained model using various metrics.
        
        Args:
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test target
            
        Returns:
            Dict[str, float]: Dictionary of evaluation metrics
        """
        try:
            logger.info("Evaluating model performance...")
            
            if self.model is None:
                raise ValueError("Model not trained. Call train_random_forest() first.")
            
            # Make predictions
            y_pred = self.model.predict(X_test)
            
            # Calculate metrics
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            
            # Calculate percentage errors
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            # Store results
            self.training_results = {
                'r2_score': r2,
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'mape': mape,
                'training_samples': len(self.X_train) if self.X_train is not None else 0,
                'test_samples': len(X_test),
                'n_features': X_test.shape[1]
            }
            
            # Log results
            logger.info("Model Evaluation Results:")
            logger.info(f"  R² Score: {r2:.4f}")
            logger.info(f"  Mean Squared Error: {mse:,.2f}")
            logger.info(f"  Root Mean Squared Error: {rmse:,.2f}")
            logger.info(f"  Mean Absolute Error: ${mae:,.2f}")
            logger.info(f"  Mean Absolute Percentage Error: {mape:.2f}%")
            
            # Additional insights
            logger.info("Model Performance Insights:")
            if r2 > 0.8:
                logger.info("  ✓ Excellent model fit (R² > 0.8)")
            elif r2 > 0.6:
                logger.info("  ✓ Good model fit (R² > 0.6)")
            elif r2 > 0.4:
                logger.info("  ⚠ Moderate model fit (R² > 0.4)")
            else:
                logger.info("  ✗ Poor model fit (R² < 0.4)")
            
            return self.training_results
            
        except Exception as e:
            logger.error(f"Error evaluating model: {e}")
            raise
    
    def save_model(self, model_filename: str = "model.pkl") -> str:
        """
        Save the trained model to disk using joblib.
        
        Args:
            model_filename (str): Name of the model file
            
        Returns:
            str: Full path to the saved model
        """
        try:
            if self.model is None:
                raise ValueError("No trained model to save. Train a model first.")
            
            # Create full file path
            model_path = self.model_save_path / model_filename
            
            # Prepare model metadata
            model_metadata = {
                'model_type': 'RandomForestRegressor',
                'target_variable': self.target_column,
                'feature_columns': self.feature_columns,
                'training_date': datetime.now().isoformat(),
                'training_results': self.training_results,
                'model_parameters': {
                    'n_estimators': self.model.n_estimators,
                    'max_depth': self.model.max_depth,
                    'min_samples_split': self.model.min_samples_split,
                    'min_samples_leaf': self.model.min_samples_leaf,
                    'random_state': self.model.random_state
                }
            }
            
            # Save model and metadata
            joblib.dump({
                'model': self.model,
                'metadata': model_metadata,
                'feature_columns': self.feature_columns,
                'target_column': self.target_column
            }, model_path)
            
            # Also save metadata separately for easy access
            metadata_path = self.model_save_path / f"{model_filename.replace('.pkl', '_metadata.json')}"
            with open(metadata_path, 'w') as f:
                json.dump(model_metadata, f, indent=2)
            
            logger.info(f"Model saved successfully to: {model_path}")
            logger.info(f"Model metadata saved to: {metadata_path}")
            
            return str(model_path)
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the trained model.
        
        Returns:
            pd.DataFrame: Feature importance rankings
        """
        try:
            if self.model is None:
                raise ValueError("Model not trained. Call train_random_forest() first.")
            
            if not hasattr(self.model, 'feature_importances_'):
                logger.warning("Model does not have feature importances")
                return pd.DataFrame()
            
            # Create feature importance dataframe
            importance_df = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # Add percentage
            importance_df['importance_percentage'] = (
                importance_df['importance'] / importance_df['importance'].sum() * 100
            )
            
            logger.info("Feature Importance Rankings:")
            for idx, row in importance_df.iterrows():
                logger.info(f"  {idx + 1}. {row['feature']}: {row['importance']:.4f} ({row['importance_percentage']:.1f}%)")
            
            return importance_df
            
        except Exception as e:
            logger.error(f"Error getting feature importance: {e}")
            raise
    
    def run_full_training_pipeline(self, 
                                n_estimators: int = 100,
                                max_depth: Optional[int] = None,
                                test_size: float = 0.2,
                                model_filename: str = "climate_risk_model.pkl") -> Dict[str, Any]:
        """
        Run the complete model training pipeline.
        
        Args:
            n_estimators (int): Number of trees in Random Forest
            max_depth (int): Maximum depth of trees
            test_size (float): Proportion of data for testing
            model_filename (str): Name for saved model file
            
        Returns:
            Dict[str, Any]: Complete training results and model info
        """
        try:
            logger.info("Starting full model training pipeline...")
            logger.info("="*60)
            
            # Step 1: Load data
            data = self.load_data()
            
            # Step 2: Prepare data
            X_train, X_test, y_train, y_test = self.prepare_data(data, test_size=test_size)
            
            # Step 3: Train model
            self.train_random_forest(
                X_train, y_train,
                n_estimators=n_estimators,
                max_depth=max_depth
            )
            
            # Step 4: Evaluate model
            evaluation_results = self.evaluate_model(X_test, y_test)
            
            # Step 5: Get feature importance
            feature_importance = self.get_feature_importance()
            
            # Step 6: Save model
            model_path = self.save_model(model_filename)
            
            # Compile complete results
            training_summary = {
                'model_path': model_path,
                'evaluation_metrics': evaluation_results,
                'feature_importance': feature_importance.to_dict('records'),
                'training_data_shape': data.shape,
                'feature_columns': self.feature_columns,
                'target_column': self.target_column,
                'model_parameters': {
                    'n_estimators': n_estimators,
                    'max_depth': max_depth,
                    'test_size': test_size
                }
            }
            
            logger.info("="*60)
            logger.info("FULL TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info(f"R² Score: {evaluation_results['r2_score']:.4f}")
            logger.info(f"Model saved to: {model_path}")
            logger.info("="*60)
            
            return training_summary
            
        except Exception as e:
            logger.error(f"Error in training pipeline: {e}")
            raise


def main():
    """
    Main function to demonstrate the model training functionality.
    """
    logger.info("Starting Climate Risk Model Training Demo...")
    
    try:
        # Initialize the trainer
        trainer = ClimateRiskModelTrainer()
        
        # Run the full training pipeline
        results = trainer.run_full_training_pipeline(
            n_estimators=100,
            max_depth=10,
            test_size=0.2,
            model_filename="climate_risk_model.pkl"
        )
        
        # Print final summary
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        print(f"Model saved to: {results['model_path']}")
        print(f"R² Score: {results['evaluation_metrics']['r2_score']:.4f}")
        print(f"RMSE: ${results['evaluation_metrics']['rmse']:,.2f}")
        print(f"MAE: ${results['evaluation_metrics']['mae']:,.2f}")
        print(f"Training samples: {results['evaluation_metrics']['training_samples']}")
        print(f"Test samples: {results['evaluation_metrics']['test_samples']}")
        print(f"Features used: {len(results['feature_columns'])}")
        
        print("\nTop 3 Most Important Features:")
        for i, feature in enumerate(results['feature_importance'][:3], 1):
            print(f"  {i}. {feature['feature']}: {feature['importance']:.4f}")
        
        print("="*60)
        
        logger.info("Model training demo completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise


if __name__ == "__main__":
    # Run the training demo when script is executed directly
    main()
