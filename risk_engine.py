#!/usr/bin/env python3
"""
ClimateFinance AI - Risk Engine Module
Handles Financial Climate Risk Index (FCRI) calculations and assessments
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import json

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class RiskCategory(Enum):
    """Risk categories for FCRI classification"""
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


@dataclass
class RiskReport:
    """
    Structured risk report data structure.
    """
    risk_score: float
    risk_category: str
    estimated_loss: float
    sector_adjusted_loss: float
    sector_multiplier: float
    calculation_timestamp: datetime
    max_loss_threshold: float


class FinancialClimateRiskEngine:
    """
    Financial Climate Risk Index (FCRI) calculation engine.
    
    This class implements the FCRI formula:
    FCRI = (predicted_financial_loss / max_loss_threshold) × 100
    
    And provides sector-specific adjustments and risk categorization.
    """
    
    def __init__(self, max_loss_threshold: float = 1000000.0):
        """
        Initialize the Financial Climate Risk Engine.
        
        Args:
            max_loss_threshold (float): Maximum loss threshold for FCRI calculation (default: $1,000,000)
        """
        self.max_loss_threshold = max_loss_threshold
        
        # Define sector multipliers as specified
        self.sector_multipliers = {
            "Port": 1.3,
            "Banking": 1.1,
            "Insurance": 1.4,
            "Agriculture": 1.2,
            "Stock Market": 1.5
        }
        
        # Define risk category thresholds
        self.risk_thresholds = {
            "low_max": 30.0,
            "medium_max": 60.0,
            "high_max": 100.0
        }
        
        logger.info(f"Financial Climate Risk Engine initialized")
        logger.info(f"Max loss threshold: ${self.max_loss_threshold:,.2f}")
        logger.info(f"Sector multipliers: {self.sector_multipliers}")
    
    def calculate_fcri(self, predicted_financial_loss: float) -> float:
        """
        Calculate Financial Climate Risk Index (FCRI).
        
        Formula: FCRI = (predicted_financial_loss / max_loss_threshold) × 100
        
        Args:
            predicted_financial_loss (float): Predicted financial loss amount
            
        Returns:
            float: FCRI score (0-100)
        """
        try:
            # Calculate FCRI using the specified formula
            fcri_score = (predicted_financial_loss / self.max_loss_threshold) * 100
            
            # Ensure the score is within valid range (0-100)
            fcri_score = max(0.0, min(100.0, fcri_score))
            
            logger.debug(f"FCRI calculation: {predicted_financial_loss:,} / {self.max_loss_threshold:,} × 100 = {fcri_score:.2f}")
            
            return fcri_score
            
        except Exception as e:
            logger.error(f"Error calculating FCRI: {e}")
            return 0.0
    
    def classify_risk(self, fcri_score: float) -> str:
        """
        Classify risk category based on FCRI score.
        
        Classification:
        - 0–30 → Low
        - 30–60 → Medium
        - 60–100 → High
        
        Args:
            fcri_score (float): FCRI score
            
        Returns:
            str: Risk category (Low, Medium, High)
        """
        try:
            if fcri_score <= self.risk_thresholds["low_max"]:
                return RiskCategory.LOW.value
            elif fcri_score <= self.risk_thresholds["medium_max"]:
                return RiskCategory.MEDIUM.value
            else:
                return RiskCategory.HIGH.value
                
        except Exception as e:
            logger.error(f"Error classifying risk: {e}")
            return RiskCategory.MEDIUM.value
    
    def apply_sector_multiplier(self, base_loss: float, sector: str) -> Tuple[float, float]:
        """
        Apply sector-specific multiplier to the base loss.
        
        Args:
            base_loss (float): Base estimated loss
            sector (str): Sector name
            
        Returns:
            Tuple[float, float]: (sector_adjusted_loss, sector_multiplier)
        """
        try:
            # Get sector multiplier (default to 1.0 if sector not found)
            sector_multiplier = self.sector_multipliers.get(sector, 1.0)
            
            # Apply sector multiplier
            sector_adjusted_loss = base_loss * sector_multiplier
            
            logger.debug(f"Sector adjustment: {base_loss:,} × {sector_multiplier} = {sector_adjusted_loss:,}")
            
            return sector_adjusted_loss, sector_multiplier
            
        except Exception as e:
            logger.error(f"Error applying sector multiplier: {e}")
            return base_loss, 1.0
    
    def generate_risk_report(self, predicted_financial_loss: float, 
                          sector: str = None) -> RiskReport:
        """
        Generate a comprehensive risk report.
        
        Args:
            predicted_financial_loss (float): Predicted financial loss amount
            sector (str): Sector name for adjustment (optional)
            
        Returns:
            RiskReport: Structured risk report
        """
        try:
            # Calculate FCRI score
            risk_score = self.calculate_fcri(predicted_financial_loss)
            
            # Classify risk category
            risk_category = self.classify_risk(risk_score)
            
            # Apply sector multiplier if sector is provided
            if sector:
                sector_adjusted_loss, sector_multiplier = self.apply_sector_multiplier(
                    predicted_financial_loss, sector
                )
            else:
                sector_adjusted_loss = predicted_financial_loss
                sector_multiplier = 1.0
            
            # Create risk report
            risk_report = RiskReport(
                risk_score=risk_score,
                risk_category=risk_category,
                estimated_loss=predicted_financial_loss,
                sector_adjusted_loss=sector_adjusted_loss,
                sector_multiplier=sector_multiplier,
                calculation_timestamp=datetime.now(),
                max_loss_threshold=self.max_loss_threshold
            )
            
            logger.info(f"Risk report generated for sector '{sector}': {risk_category} risk ({risk_score:.2f})")
            
            return risk_report
            
        except Exception as e:
            logger.error(f"Error generating risk report: {e}")
            # Return a default risk report
            return RiskReport(
                risk_score=0.0,
                risk_category=RiskCategory.MEDIUM.value,
                estimated_loss=0.0,
                sector_adjusted_loss=0.0,
                sector_multiplier=1.0,
                calculation_timestamp=datetime.now(),
                max_loss_threshold=self.max_loss_threshold
            )
    
    def risk_report_to_dict(self, risk_report: RiskReport) -> Dict[str, Any]:
        """
        Convert RiskReport object to structured dictionary.
        
        Args:
            risk_report (RiskReport): Risk report object
            
        Returns:
            Dict[str, Any]: Structured dictionary representation
        """
        try:
            if not risk_report:
                return {}
            
            risk_dict = {
                'risk_score': round(risk_report.risk_score, 2),
                'risk_category': risk_report.risk_category,
                'estimated_loss': {
                    'value': float(risk_report.estimated_loss),
                    'currency': 'USD',
                    'formatted': f"${risk_report.estimated_loss:,.2f}"
                },
                'sector_adjusted_loss': {
                    'value': float(risk_report.sector_adjusted_loss),
                    'currency': 'USD',
                    'formatted': f"${risk_report.sector_adjusted_loss:,.2f}"
                },
                'sector_multiplier': float(risk_report.sector_multiplier),
                'calculation_metadata': {
                    'timestamp': risk_report.calculation_timestamp.isoformat(),
                    'max_loss_threshold': {
                        'value': float(risk_report.max_loss_threshold),
                        'currency': 'USD',
                        'formatted': f"${risk_report.max_loss_threshold:,.2f}"
                    },
                    'fcri_formula': '(predicted_financial_loss / max_loss_threshold) × 100'
                },
                'risk_classification': {
                    'low_threshold': self.risk_thresholds["low_max"],
                    'medium_threshold': self.risk_thresholds["medium_max"],
                    'high_threshold': self.risk_thresholds["high_max"],
                    'classification_scheme': '0-30: Low, 30-60: Medium, 60-100: High'
                }
            }
            
            return risk_dict
            
        except Exception as e:
            logger.error(f"Error converting risk report to dictionary: {e}")
            return {}
    
    def batch_calculate_risk(self, loss_predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Calculate risk for multiple predictions in batch.
        
        Args:
            loss_predictions (List[Dict[str, Any]]): List of predictions with 'loss' and 'sector' keys
            
        Returns:
            List[Dict[str, Any]]: List of risk reports
        """
        try:
            risk_reports = []
            
            for i, prediction in enumerate(loss_predictions):
                try:
                    predicted_loss = prediction.get('loss', 0.0)
                    sector = prediction.get('sector', None)
                    
                    # Generate risk report
                    risk_report = self.generate_risk_report(predicted_loss, sector)
                    risk_dict = self.risk_report_to_dict(risk_report)
                    
                    # Add additional metadata
                    risk_dict['prediction_index'] = i
                    risk_dict['input_data'] = {
                        'predicted_loss': predicted_loss,
                        'sector': sector
                    }
                    
                    risk_reports.append(risk_dict)
                    
                except Exception as e:
                    logger.error(f"Error processing prediction {i}: {e}")
                    continue
            
            logger.info(f"Batch risk calculation completed for {len(risk_reports)} predictions")
            
            return risk_reports
            
        except Exception as e:
            logger.error(f"Error in batch risk calculation: {e}")
            return []
    
    def get_engine_configuration(self) -> Dict[str, Any]:
        """
        Get current engine configuration.
        
        Returns:
            Dict[str, Any]: Current configuration
        """
        try:
            config = {
                'max_loss_threshold': {
                    'value': self.max_loss_threshold,
                    'formatted': f"${self.max_loss_threshold:,.2f}"
                },
                'sector_multipliers': self.sector_multipliers.copy(),
                'risk_thresholds': self.risk_thresholds.copy(),
                'fcri_formula': '(predicted_financial_loss / max_loss_threshold) × 100',
                'risk_classification': {
                    'low': f'0-{self.risk_thresholds["low_max"]}',
                    'medium': f'{self.risk_thresholds["low_max"]}-{self.risk_thresholds["medium_max"]}',
                    'high': f'{self.risk_thresholds["medium_max"]}-{self.risk_thresholds["high_max"]}'
                }
            }
            
            return config
            
        except Exception as e:
            logger.error(f"Error getting engine configuration: {e}")
            return {}


def main():
    """
    Main function to demonstrate the Financial Climate Risk Engine functionality.
    """
    logger.info("Starting Financial Climate Risk Engine Demo...")
    
    try:
        # Initialize the risk engine
        risk_engine = FinancialClimateRiskEngine(max_loss_threshold=1000000.0)
        
        # Display engine configuration
        config = risk_engine.get_engine_configuration()
        print("\n" + "="*60)
        print("FINANCIAL CLIMATE RISK ENGINE CONFIGURATION")
        print("="*60)
        print(f"Max Loss Threshold: {config['max_loss_threshold']['formatted']}")
        print(f"FCRI Formula: {config['fcri_formula']}")
        print(f"Risk Classification: {config['risk_classification']}")
        print(f"Sector Multipliers: {config['sector_multipliers']}")
        print("="*60)
        
        # Test with different scenarios
        test_scenarios = [
            {"loss": 100000, "sector": "Banking"},
            {"loss": 500000, "sector": "Port"},
            {"loss": 800000, "sector": "Insurance"},
            {"loss": 1200000, "sector": "Agriculture"},
            {"loss": 2000000, "sector": "Stock Market"}
        ]
        
        print("\n" + "="*60)
        print("RISK ASSESSMENT SCENARIOS")
        print("="*60)
        
        for i, scenario in enumerate(test_scenarios, 1):
            predicted_loss = scenario["loss"]
            sector = scenario["sector"]
            
            # Generate risk report
            risk_report = risk_engine.generate_risk_report(predicted_loss, sector)
            risk_dict = risk_engine.risk_report_to_dict(risk_report)
            
            print(f"\nScenario {i}: {sector} Sector")
            print(f"Predicted Loss: {risk_dict['estimated_loss']['formatted']}")
            print(f"Risk Score: {risk_dict['risk_score']:.2f}")
            print(f"Risk Category: {risk_dict['risk_category']}")
            print(f"Sector Adjusted Loss: {risk_dict['sector_adjusted_loss']['formatted']}")
            print(f"Sector Multiplier: {risk_dict['sector_multiplier']}")
        
        logger.info("Financial Climate Risk Engine demo completed!")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise


if __name__ == "__main__":
    # Run the risk engine demo when script is executed directly
    main()
