#!/usr/bin/env python3
"""
ClimateFinance AI - Prediction Engine Module
Handles real-time climate risk predictions using trained models
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import joblib
import json
from datetime import datetime, timedelta
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ClimateRiskPredictionEngine:
    """
    A comprehensive class for generating climate risk predictions using trained models.
    
    This class provides methods to:
    - Load trained models from disk
    - Generate realistic climate data simulations
    - Predict financial losses for future periods
    - Calculate risk scores based on predictions
    - Generate forecast reports with confidence intervals
    """
    
    def __init__(self, model_path: str = "models/model.pkl"):
        """
        Initialize the ClimateRiskPredictionEngine.
        
        Args:
            model_path (str): Path to the trained model file
        """
        self.model_path = Path(model_path)
        self.model = None
        self.feature_columns = []
        self.target_column = None
        self.model_metadata = {}
        
        # Prediction parameters
        self.prediction_days = 30
        self.risk_thresholds = {
            'low': 100000,      # $100K
            'medium': 500000,    # $500K
            'high': 1000000,     # $1M
            'critical': 2000000   # $2M
        }
        
        logger.info(f"ClimateRiskPredictionEngine initialized. Model path: {self.model_path}")
    
    def load_trained_model(self) -> bool:
        """
        Load the trained model and metadata from disk.
        
        Returns:
            bool: True if model loaded successfully, False otherwise
            
        Raises:
            FileNotFoundError: If model file doesn't exist
            Exception: For model loading errors
        """
        try:
            logger.info(f"Loading trained model from {self.model_path}")
            
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            # Load the complete model object
            model_data = joblib.load(self.model_path)
            
            # Extract components
            self.model = model_data['model']
            self.feature_columns = model_data['feature_columns']
            self.target_column = model_data['target_column']
            self.model_metadata = model_data['metadata']
            
            logger.info("Model loaded successfully!")
            logger.info(f"Model type: {self.model_metadata.get('model_type', 'Unknown')}")
            logger.info(f"Target variable: {self.target_column}")
            logger.info(f"Feature columns: {self.feature_columns}")
            logger.info(f"Training date: {self.model_metadata.get('training_date', 'Unknown')}")
            
            # Log model performance from training
            training_results = self.model_metadata.get('training_results', {})
            if training_results:
                logger.info(f"Training R² Score: {training_results.get('r2_score', 'N/A'):.4f}")
                logger.info(f"Training RMSE: ${training_results.get('rmse', 0):,.2f}")
            
            return True
            
        except FileNotFoundError as e:
            logger.error(f"Model file not found: {e}")
            return False
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def generate_climate_simulation(self, start_date: datetime = None, 
                               days: int = 30) -> pd.DataFrame:
        """
        Generate realistic simulated climate data for the specified period.
        
        Args:
            start_date (datetime): Starting date for simulation (default: today)
            days (int): Number of days to simulate
            
        Returns:
            pd.DataFrame: Simulated climate data with realistic trends
        """
        try:
            if start_date is None:
                start_date = datetime.now()
            
            logger.info(f"Generating climate simulation for {days} days starting from {start_date}")
            
            # Create date range
            date_range = pd.date_range(
                start=start_date,
                periods=days,
                freq='D'
            )
            
            # Initialize simulation data
            simulation_data = pd.DataFrame({
                'date': date_range
            })
            
            # Generate realistic climate patterns with seasonal trends
            simulation_data = self._add_temperature_simulation(simulation_data, start_date)
            simulation_data = self._add_rainfall_simulation(simulation_data, start_date)
            simulation_data = self._add_wind_speed_simulation(simulation_data, start_date)
            simulation_data = self._add_cyclone_intensity_simulation(simulation_data, start_date)
            
            # Add some random noise for realism
            np.random.seed(42)  # For reproducibility
            for col in ['temperature', 'rainfall', 'wind_speed', 'cyclone_intensity']:
                if col in simulation_data.columns:
                    noise = np.random.normal(0, simulation_data[col].std() * 0.1, len(simulation_data))
                    simulation_data[col] = np.maximum(0, simulation_data[col] + noise)
            
            logger.info(f"Climate simulation generated with {len(simulation_data)} records")
            logger.info(f"Simulation date range: {simulation_data['date'].min()} to {simulation_data['date'].max()}")
            
            return simulation_data
            
        except Exception as e:
            logger.error(f"Error generating climate simulation: {e}")
            raise
    
    def _add_temperature_simulation(self, data: pd.DataFrame, start_date: datetime) -> pd.DataFrame:
        """
        Add realistic temperature simulation with seasonal patterns.
        """
        # Base temperature with seasonal variation
        day_of_year = data['date'].dt.dayofyear
        seasonal_temp = 20 + 10 * np.sin(2 * np.pi * day_of_year / 365.25)
        
        # Add daily variation
        daily_variation = 3 * np.sin(2 * np.pi * data['date'].dt.hour / 24)
        
        # Add trend (slight warming trend)
        days_since_start = (data['date'] - start_date).dt.days
        trend = 0.01 * days_since_start
        
        # Combine all factors
        base_temp = seasonal_temp + daily_variation + trend
        
        # Add random weather events
        weather_events = np.random.choice([0, 1, 2], size=len(data), p=[0.85, 0.12, 0.03])
        temp_spikes = weather_events * np.random.uniform(-5, 8, size=len(data))
        
        data['temperature'] = base_temp + temp_spikes
        return data
    
    def _add_rainfall_simulation(self, data: pd.DataFrame, start_date: datetime) -> pd.DataFrame:
        """
        Add realistic rainfall simulation with seasonal patterns.
        """
        # Seasonal rainfall pattern (more rain in certain months)
        day_of_year = data['date'].dt.dayofyear
        seasonal_rain = 50 + 30 * np.cos(2 * np.pi * (day_of_year - 80) / 365.25)
        
        # Add random rainfall events
        rain_probability = 0.3  # 30% chance of rain on any given day
        rain_events = np.random.random(size=len(data)) < rain_probability
        
        # Generate rainfall amounts
        rainfall_amounts = np.where(
            rain_events,
            np.random.exponential(scale=seasonal_rain, size=len(data)),
            0
        )
        
        # Add some extreme weather days
        extreme_events = np.random.choice([0, 1], size=len(data), p=[0.95, 0.05])
        extreme_rain = extreme_events * np.random.uniform(100, 300, size=len(data))
        
        data['rainfall'] = np.maximum(0, rainfall_amounts + extreme_rain)
        return data
    
    def _add_wind_speed_simulation(self, data: pd.DataFrame, start_date: datetime) -> pd.DataFrame:
        """
        Add realistic wind speed simulation.
        """
        # Base wind speed with seasonal variation
        day_of_year = data['date'].dt.dayofyear
        seasonal_wind = 15 + 8 * np.sin(2 * np.pi * day_of_year / 365.25)
        
        # Add daily variation
        daily_variation = 3 * np.sin(2 * np.pi * data['date'].dt.hour / 24)
        
        # Random wind events
        wind_events = np.random.random(size=len(data))
        wind_gusts = np.where(wind_events > 0.8, np.random.uniform(10, 25, size=len(data)), 0)
        
        data['wind_speed'] = np.maximum(0, seasonal_wind + daily_variation + wind_gusts)
        return data
    
    def _add_cyclone_intensity_simulation(self, data: pd.DataFrame, start_date: datetime) -> pd.DataFrame:
        """
        Add realistic cyclone intensity simulation.
        """
        # Cyclone season (more frequent in certain months)
        day_of_year = data['date'].dt.dayofyear
        cyclone_season = ((day_of_year >= 180) & (day_of_year <= 300))  # June-November
        
        # Base cyclone probability
        base_probability = 0.02  # 2% base chance
        seasonal_multiplier = np.where(cyclone_season, 3.0, 0.5)  # 3x more likely in season
        
        # Generate cyclone events
        cyclone_probability = base_probability * seasonal_multiplier
        cyclone_events = np.random.random(size=len(data)) < cyclone_probability
        
        # Cyclone intensity (0-10 scale)
        cyclone_intensity = np.where(
            cyclone_events,
            np.random.uniform(3, 9, size=len(data)),
            0
        )
        
        # Add decay for existing cyclones
        for i in range(1, len(data)):
            if cyclone_intensity[i-1] > 0 and cyclone_intensity[i] == 0:
                # Cyclone ended yesterday, add some residual effect
                cyclone_intensity[i] = cyclone_intensity[i-1] * 0.3
        
        data['cyclone_intensity'] = cyclone_intensity
        return data
    
    def predict_financial_losses(self, climate_data: pd.DataFrame) -> pd.DataFrame:
        """
        Predict financial losses using the trained model.
        
        Args:
            climate_data (pd.DataFrame): Climate data for prediction
            
        Returns:
            pd.DataFrame: Data with predicted financial losses
        """
        try:
            if self.model is None:
                raise ValueError("Model not loaded. Call load_trained_model() first.")
            
            logger.info("Predicting financial losses using trained model...")
            
            # Prepare features for prediction
            feature_data = climate_data[self.feature_columns].copy()
            
            # Make predictions
            predictions = self.model.predict(feature_data)
            
            # Ensure predictions are non-negative
            predictions = np.maximum(0, predictions)
            
            # Add predictions to the dataframe
            result_data = climate_data.copy()
            result_data['predicted_loss'] = predictions
            
            logger.info(f"Predictions generated for {len(predictions)} days")
            logger.info(f"Prediction range: ${predictions.min():,.2f} to ${predictions.max():,.2f}")
            logger.info(f"Average predicted loss: ${predictions.mean():,.2f}")
            
            return result_data
            
        except Exception as e:
            logger.error(f"Error predicting financial losses: {e}")
            raise
    
    def calculate_risk_scores(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate risk scores based on predicted financial losses.
        
        Args:
            data (pd.DataFrame): Data with predicted losses
            
        Returns:
            pd.DataFrame: Data with calculated risk scores (0-100)
        """
        try:
            logger.info("Calculating risk scores from predicted losses...")
            
            # Normalize losses to risk scores (0-100 scale)
            max_loss = self.risk_thresholds['critical']
            min_loss = 0
            
            # Calculate risk scores using sigmoid-like function for smooth scaling
            losses = data['predicted_loss'].values
            risk_scores = 100 * (losses / (losses + max_loss)) * 2  # Sigmoid-like scaling
            
            # Alternative: Use piecewise linear scaling
            risk_scores = np.where(
                losses <= self.risk_thresholds['low'],
                (losses / self.risk_thresholds['low']) * 25,
                np.where(
                    losses <= self.risk_thresholds['medium'],
                    25 + ((losses - self.risk_thresholds['low']) / 
                            (self.risk_thresholds['medium'] - self.risk_thresholds['low'])) * 25,
                    np.where(
                        losses <= self.risk_thresholds['high'],
                        50 + ((losses - self.risk_thresholds['medium']) / 
                                (self.risk_thresholds['high'] - self.risk_thresholds['medium'])) * 25,
                        np.where(
                            losses <= self.risk_thresholds['critical'],
                            75 + ((losses - self.risk_thresholds['high']) / 
                                    (self.risk_thresholds['critical'] - self.risk_thresholds['high'])) * 25,
                            100
                        )
                    )
                )
            )
            
            # Add risk scores to dataframe
            result_data = data.copy()
            result_data['predicted_risk_score'] = risk_scores
            
            # Add risk categories
            risk_categories = []
            for score in risk_scores:
                if score <= 25:
                    risk_categories.append('Low')
                elif score <= 50:
                    risk_categories.append('Medium')
                elif score <= 75:
                    risk_categories.append('High')
                else:
                    risk_categories.append('Critical')
            
            result_data['risk_category'] = risk_categories
            
            logger.info(f"Risk scores calculated. Range: {risk_scores.min():.1f} to {risk_scores.max():.1f}")
            logger.info(f"Risk distribution: {pd.Series(risk_categories).value_counts().to_dict()}")
            
            return result_data
            
        except Exception as e:
            logger.error(f"Error calculating risk scores: {e}")
            raise
    
    def generate_forecast_report(self, forecast_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate a comprehensive forecast report.
        
        Args:
            forecast_data (pd.DataFrame): Complete forecast data
            
        Returns:
            Dict[str, Any]: Comprehensive forecast report
        """
        try:
            logger.info("Generating forecast report...")
            
            # Calculate summary statistics
            total_predicted_loss = forecast_data['predicted_loss'].sum()
            average_daily_loss = forecast_data['predicted_loss'].mean()
            max_loss = forecast_data['predicted_loss'].max()
            average_risk_score = forecast_data['predicted_risk_score'].mean()
            
            # Risk distribution
            risk_distribution = forecast_data['risk_category'].value_counts().to_dict()
            
            # High-risk days (score > 75)
            high_risk_days = len(forecast_data[forecast_data['predicted_risk_score'] > 75])
            
            # Trend analysis
            losses = forecast_data['predicted_loss'].values
            if len(losses) > 1:
                trend = np.polyfit(range(len(losses)), losses, 1)[0]  # Linear trend
            else:
                trend = 0
            
            report = {
                'forecast_period': {
                    'start_date': forecast_data['date'].min().isoformat(),
                    'end_date': forecast_data['date'].max().isoformat(),
                    'total_days': len(forecast_data)
                },
                'financial_loss_summary': {
                    'total_predicted_loss': float(total_predicted_loss),
                    'average_daily_loss': float(average_daily_loss),
                    'maximum_predicted_loss': float(max_loss),
                    'minimum_predicted_loss': float(forecast_data['predicted_loss'].min())
                },
                'risk_summary': {
                    'average_risk_score': float(average_risk_score),
                    'maximum_risk_score': float(forecast_data['predicted_risk_score'].max()),
                    'minimum_risk_score': float(forecast_data['predicted_risk_score'].min()),
                    'high_risk_days': high_risk_days,
                    'risk_distribution': risk_distribution
                },
                'trend_analysis': {
                    'loss_trend': float(trend),
                    'trend_direction': 'Increasing' if trend > 0 else 'Decreasing' if trend < 0 else 'Stable',
                    'volatility': float(np.std(losses))
                },
                'model_info': {
                    'model_type': self.model_metadata.get('model_type', 'Unknown'),
                    'training_date': self.model_metadata.get('training_date', 'Unknown'),
                    'training_r2_score': self.model_metadata.get('training_results', {}).get('r2_score', 0)
                }
            }
            
            logger.info("Forecast report generated successfully")
            return report
            
        except Exception as e:
            logger.error(f"Error generating forecast report: {e}")
            raise
    
    def run_prediction_pipeline(self, days: int = 30, 
                           start_date: datetime = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run the complete prediction pipeline.
        
        Args:
            days (int): Number of days to predict
            start_date (datetime): Starting date for prediction
            
        Returns:
            Tuple: (forecast_dataframe, forecast_report)
        """
        try:
            logger.info("Starting climate risk prediction pipeline...")
            logger.info("="*60)
            
            # Step 1: Load trained model
            if not self.load_trained_model():
                raise RuntimeError("Failed to load trained model")
            
            # Step 2: Generate climate simulation
            climate_data = self.generate_climate_simulation(start_date, days)
            
            # Step 3: Predict financial losses
            prediction_data = self.predict_financial_losses(climate_data)
            
            # Step 4: Calculate risk scores
            forecast_data = self.calculate_risk_scores(prediction_data)
            
            # Step 5: Generate forecast report
            forecast_report = self.generate_forecast_report(forecast_data)
            
            # Step 6: Prepare final forecast dataframe
            final_forecast = forecast_data[['date', 'predicted_loss', 'predicted_risk_score']].copy()
            final_forecast = final_forecast.round(2)  # Round to 2 decimal places
            
            logger.info("="*60)
            logger.info("PREDICTION PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info(f"Forecast period: {forecast_report['forecast_period']['total_days']} days")
            logger.info(f"Average predicted loss: ${forecast_report['financial_loss_summary']['average_daily_loss']:,.2f}")
            logger.info(f"Average risk score: {forecast_report['risk_summary']['average_risk_score']:.1f}")
            logger.info("="*60)
            
            return final_forecast, forecast_report
            
        except Exception as e:
            logger.error(f"Error in prediction pipeline: {e}")
            raise
    
    def save_forecast(self, forecast_data: pd.DataFrame, 
                    forecast_report: Dict[str, Any],
                    filename_prefix: str = "climate_risk_forecast") -> Tuple[str, str]:
        """
        Save forecast data and report to files.
        
        Args:
            forecast_data (pd.DataFrame): Forecast dataframe
            forecast_report (Dict): Forecast report
            filename_prefix (str): Prefix for saved files
            
        Returns:
            Tuple: (forecast_file_path, report_file_path)
        """
        try:
            # Create timestamp for filenames
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save forecast data
            forecast_filename = f"{filename_prefix}_{timestamp}.csv"
            forecast_path = Path(forecast_filename)
            forecast_data.to_csv(forecast_path, index=False)
            
            # Save forecast report
            report_filename = f"{filename_prefix}_report_{timestamp}.json"
            report_path = Path(report_filename)
            with open(report_path, 'w') as f:
                json.dump(forecast_report, f, indent=2, default=str)
            
            logger.info(f"Forecast data saved to: {forecast_path}")
            logger.info(f"Forecast report saved to: {report_path}")
            
            return str(forecast_path), str(report_path)
            
        except Exception as e:
            logger.error(f"Error saving forecast: {e}")
            raise


def main():
    """
    Main function to demonstrate the prediction engine functionality.
    """
    logger.info("Starting Climate Risk Prediction Engine Demo...")
    
    try:
        # Initialize the prediction engine
        predictor = ClimateRiskPredictionEngine()
        
        # Run the full prediction pipeline
        forecast_data, forecast_report = predictor.run_prediction_pipeline(
            days=30,
            start_date=datetime.now()
        )
        
        # Save the results
        forecast_file, report_file = predictor.save_forecast(forecast_data, forecast_report)
        
        # Display summary
        print("\n" + "="*60)
        print("CLIMATE RISK FORECAST SUMMARY")
        print("="*60)
        print(f"Forecast Period: {forecast_report['forecast_period']['total_days']} days")
        print(f"Date Range: {forecast_report['forecast_period']['start_date']} to {forecast_report['forecast_period']['end_date']}")
        print(f"Total Predicted Loss: ${forecast_report['financial_loss_summary']['total_predicted_loss']:,.2f}")
        print(f"Average Daily Loss: ${forecast_report['financial_loss_summary']['average_daily_loss']:,.2f}")
        print(f"Maximum Daily Loss: ${forecast_report['financial_loss_summary']['maximum_predicted_loss']:,.2f}")
        print(f"Average Risk Score: {forecast_report['risk_summary']['average_risk_score']:.1f}")
        print(f"High-Risk Days: {forecast_report['risk_summary']['high_risk_days']}")
        print(f"Trend: {forecast_report['trend_analysis']['trend_direction']}")
        print(f"Files saved: {forecast_file} and {report_file}")
        
        # Display sample forecast
        print("\nSample 7-Day Forecast:")
        print("-" * 40)
        sample_forecast = forecast_data.head(7)
        for _, row in sample_forecast.iterrows():
            print(f"{row['date'].strftime('%Y-%m-%d')} | "
                  f"Loss: ${row['predicted_loss']:,.2f} | "
                  f"Risk: {row['predicted_risk_score']:.1f}")
        
        print("="*60)
        
        logger.info("Prediction engine demo completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise


if __name__ == "__main__":
    # Run the prediction demo when script is executed directly
    main()
