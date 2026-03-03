#!/usr/bin/env python3
"""
ClimateFinance AI - API Integration Module
Handles integration with external climate and weather APIs
"""

import logging
import requests
import json
from typing import Dict, Optional, Any, Union
from datetime import datetime, timedelta
import os
from pathlib import Path
import time
from dataclasses import dataclass
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class WeatherData:
    """
    Data class for structured weather information.
    """
    location: str
    timestamp: datetime
    temperature: float
    rainfall: float
    wind_speed: float
    humidity: Optional[float] = None
    pressure: Optional[float] = None
    weather_description: Optional[str] = None
    api_source: str = "OpenWeatherMap"


class OpenWeatherMapAPI:
    """
    Integration class for OpenWeatherMap API to fetch current weather data.
    
    This class provides methods to:
    - Fetch current weather data for specific locations
    - Convert API responses to structured dictionaries
    - Handle API errors and rate limiting
    - Cache responses to minimize API calls
    """
    
    def __init__(self, api_key: str = None, config_file: str = "config.json"):
        """
        Initialize OpenWeatherMap API integration.
        
        Args:
            api_key (str): OpenWeatherMap API key (optional, can be loaded from config)
            config_file (str): Path to configuration file
        """
        self.api_key = api_key
        self.config_file = Path(config_file)
        self.base_url = "https://api.openweathermap.org/data/2.5"
        self.session = requests.Session()
        
        # Rate limiting settings
        self.rate_limit_delay = 1.0  # seconds between requests
        self.last_request_time = 0
        
        # Cache settings
        self.cache_duration = 300  # 5 minutes
        self.cache = {}
        
        # Load configuration if API key not provided
        if not self.api_key:
            self._load_configuration()
        
        # Validate API key
        if not self.api_key:
            raise ValueError("OpenWeatherMap API key is required. Set OPENWEATHER_API_KEY environment variable or provide in config file.")
        
        logger.info(f"OpenWeatherMap API integration initialized")
        logger.info(f"API Base URL: {self.base_url}")
    
    def _load_configuration(self) -> None:
        """
        Load API configuration from environment variables or config file.
        
        Priority: Environment variables > Config file
        """
        try:
            # First try environment variables
            self.api_key = os.getenv('OPENWEATHER_API_KEY')
            
            if self.api_key:
                logger.info("API key loaded from environment variables")
                return
            
            # Then try config file
            if self.config_file.exists():
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                
                if 'openweathermap' in config and 'api_key' in config['openweathermap']:
                    self.api_key = config['openweathermap']['api_key']
                    logger.info("API key loaded from configuration file")
                    return
            
            logger.warning("No API key found in environment variables or config file")
            
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise
    
    def _rate_limit_check(self) -> None:
        """
        Implement rate limiting to avoid API abuse.
        """
        current_time = time.time()
        time_since_last_request = current_time - self.last_request_time
        
        if time_since_last_request < self.rate_limit_delay:
            sleep_time = self.rate_limit_delay - time_since_last_request
            logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f} seconds")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def _get_cache_key(self, endpoint: str, params: Dict) -> str:
        """
        Generate cache key for API requests.
        
        Args:
            endpoint (str): API endpoint
            params (Dict): Request parameters
            
        Returns:
            str: Cache key
        """
        param_str = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        return f"{endpoint}?{param_str}"
    
    def _get_cached_response(self, cache_key: str) -> Optional[Dict]:
        """
        Get cached response if available and not expired.
        
        Args:
            cache_key (str): Cache key
            
        Returns:
            Optional[Dict]: Cached response or None
        """
        if cache_key in self.cache:
            cached_data = self.cache[cache_key]
            if time.time() - cached_data['timestamp'] < self.cache_duration:
                logger.debug(f"Using cached response for {cache_key}")
                return cached_data['data']
            else:
                # Remove expired cache
                del self.cache[cache_key]
        
        return None
    
    def _cache_response(self, cache_key: str, data: Dict) -> None:
        """
        Cache API response.
        
        Args:
            cache_key (str): Cache key
            data (Dict): Response data
        """
        self.cache[cache_key] = {
            'data': data,
            'timestamp': time.time()
        }
    
    def _make_api_request(self, endpoint: str, params: Dict) -> Dict:
        """
        Make API request with proper error handling and rate limiting.
        
        Args:
            endpoint (str): API endpoint
            params (Dict): Request parameters
            
        Returns:
            Dict: API response data
            
        Raises:
            requests.RequestException: For API request failures
            ValueError: For invalid responses
        """
        try:
            # Check cache first
            cache_key = self._get_cache_key(endpoint, params)
            cached_response = self._get_cached_response(cache_key)
            if cached_response:
                return cached_response
            
            # Rate limiting
            self._rate_limit_check()
            
            # Add API key to parameters
            params['appid'] = self.api_key
            
            logger.info(f"Making API request to {endpoint}")
            logger.debug(f"Request parameters: {params}")
            
            # Make request
            response = self.session.get(
                f"{self.base_url}/{endpoint}",
                params=params,
                timeout=30
            )
            
            # Check response status
            response.raise_for_status()
            
            # Parse JSON response
            data = response.json()
            
            # Cache successful response
            self._cache_response(cache_key, data)
            
            logger.info(f"API request successful for {endpoint}")
            return data
            
        except requests.exceptions.Timeout:
            logger.error(f"API request timeout for {endpoint}")
            raise requests.RequestException("API request timeout")
        
        except requests.exceptions.ConnectionError:
            logger.error(f"Connection error for API request to {endpoint}")
            raise requests.RequestException("Connection error")
        
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error for API request: {e}")
            if e.response.status_code == 401:
                raise ValueError("Invalid API key")
            elif e.response.status_code == 404:
                raise ValueError("Location not found")
            elif e.response.status_code == 429:
                raise ValueError("API rate limit exceeded")
            else:
                raise requests.RequestException(f"HTTP error: {e.response.status_code}")
        
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            raise requests.RequestException(f"Request failed: {str(e)}")
        
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON response: {e}")
            raise ValueError("Invalid API response format")
        
        except Exception as e:
            logger.error(f"Unexpected error in API request: {e}")
            raise
    
    def get_current_weather(self, city: str, country_code: str = None, 
                         units: str = "metric") -> Optional[WeatherData]:
        """
        Fetch current weather data for a specific city.
        
        Args:
            city (str): City name (e.g., "Visakhapatnam")
            country_code (str): Country code (optional, e.g., "IN")
            units (str): Units for temperature ("metric" for Celsius, "imperial" for Fahrenheit)
            
        Returns:
            Optional[WeatherData]: Structured weather data or None if failed
        """
        try:
            # Build location string
            location = city
            if country_code:
                location = f"{city},{country_code}"
            
            # Prepare API parameters
            params = {
                'q': location,
                'units': units
            }
            
            # Make API request
            response_data = self._make_api_request("weather", params)
            
            # Convert to structured weather data
            weather_data = self._parse_current_weather_response(response_data)
            
            logger.info(f"Successfully fetched weather data for {location}")
            return weather_data
            
        except Exception as e:
            logger.error(f"Failed to fetch weather data for {city}: {e}")
            return None
    
    def _parse_current_weather_response(self, response_data: Dict) -> WeatherData:
        """
        Parse OpenWeatherMap current weather response into structured data.
        
        Args:
            response_data (Dict): Raw API response
            
        Returns:
            WeatherData: Structured weather information
        """
        try:
            # Extract main weather data
            main_data = response_data.get('main', {})
            weather_data = response_data.get('weather', [{}])[0]
            wind_data = response_data.get('wind', {})
            rain_data = response_data.get('rain', {})
            
            # Extract coordinates
            coord_data = response_data.get('coord', {})
            lat = coord_data.get('lat', 0)
            lon = coord_data.get('lon', 0)
            
            # Build location string
            city_name = response_data.get('name', 'Unknown')
            country = response_data.get('sys', {}).get('country', '')
            location = f"{city_name}, {country}" if country else city_name
            
            # Extract weather information
            temperature = main_data.get('temp', 0.0)
            humidity = main_data.get('humidity', 0.0)
            pressure = main_data.get('pressure', 0.0)
            wind_speed = wind_data.get('speed', 0.0)
            rainfall = rain_data.get('1h', 0.0)  # Rainfall in last 1 hour
            weather_description = weather_data.get('description', '')
            
            # Create WeatherData object
            weather_obj = WeatherData(
                location=location,
                timestamp=datetime.now(),
                temperature=float(temperature),
                rainfall=float(rainfall),
                wind_speed=float(wind_speed),
                humidity=float(humidity) if humidity else None,
                pressure=float(pressure) if pressure else None,
                weather_description=weather_description,
                api_source="OpenWeatherMap"
            )
            
            logger.debug(f"Parsed weather data: {weather_obj}")
            return weather_obj
            
        except Exception as e:
            logger.error(f"Error parsing weather response: {e}")
            raise ValueError(f"Failed to parse weather response: {str(e)}")
    
    def get_weather_for_visakhapatnam(self, units: str = "metric") -> Optional[WeatherData]:
        """
        Convenience method to fetch weather data specifically for Visakhapatnam, India.
        
        Args:
            units (str): Units for temperature ("metric" for Celsius, "imperial" for Fahrenheit)
            
        Returns:
            Optional[WeatherData]: Weather data for Visakhapatnam or None if failed
        """
        try:
            logger.info("Fetching weather data for Visakhapatnam, India")
            return self.get_current_weather("Visakhapatnam", "IN", units)
        
        except Exception as e:
            logger.error(f"Failed to fetch weather for Visakhapatnam: {e}")
            return None
    
    def weather_to_dict(self, weather_data: WeatherData) -> Dict[str, Any]:
        """
        Convert WeatherData object to structured dictionary.
        
        Args:
            weather_data (WeatherData): Weather data object
            
        Returns:
            Dict[str, Any]: Structured dictionary representation
        """
        try:
            if not weather_data:
                return {}
            
            weather_dict = {
                'location': weather_data.location,
                'timestamp': weather_data.timestamp.isoformat(),
                'temperature': {
                    'value': weather_data.temperature,
                    'unit': 'celsius'
                },
                'rainfall': {
                    'value': weather_data.rainfall,
                    'unit': 'mm',
                    'period': 'last_1_hour'
                },
                'wind_speed': {
                    'value': weather_data.wind_speed,
                    'unit': 'm/s'
                },
                'humidity': {
                    'value': weather_data.humidity,
                    'unit': 'percent'
                } if weather_data.humidity is not None else None,
                'pressure': {
                    'value': weather_data.pressure,
                    'unit': 'hPa'
                } if weather_data.pressure is not None else None,
                'weather_description': weather_data.weather_description,
                'api_source': weather_data.api_source,
                'data_quality': {
                    'is_cached': False,
                    'last_updated': weather_data.timestamp.isoformat()
                }
            }
            
            # Remove None values
            weather_dict = {k: v for k, v in weather_dict.items() if v is not None}
            
            return weather_dict
            
        except Exception as e:
            logger.error(f"Error converting weather data to dictionary: {e}")
            return {}
    
    def test_api_connection(self) -> bool:
        """
        Test API connection with a simple request.
        
        Returns:
            bool: True if connection successful, False otherwise
        """
        try:
            logger.info("Testing OpenWeatherMap API connection...")
            
            # Test with a simple weather request for London
            weather_data = self.get_current_weather("London", "GB")
            
            if weather_data:
                logger.info("API connection test successful")
                return True
            else:
                logger.error("API connection test failed: No data returned")
                return False
                
        except Exception as e:
            logger.error(f"API connection test failed: {e}")
            return False


def main():
    """
    Main function to demonstrate the API integration functionality.
    """
    logger.info("Starting Weather API Integration Demo...")
    
    try:
        # Initialize OpenWeatherMap API
        weather_api = OpenWeatherMapAPI()
        
        # Test API connection
        if not weather_api.test_api_connection():
            logger.error("API connection test failed. Please check your API key.")
            return
        
        # Get weather data for Visakhapatnam
        logger.info("Fetching weather data for Visakhapatnam...")
        visakhapatnam_weather = weather_api.get_weather_for_visakhapatnam()
        
        if visakhapatnam_weather:
            # Convert to structured dictionary
            weather_dict = weather_api.weather_to_dict(visakhapatnam_weather)
            
            # Display results
            print("\n" + "="*60)
            print("WEATHER DATA FOR VISAKHAPATNAM")
            print("="*60)
            print(f"Location: {weather_dict['location']}")
            print(f"Timestamp: {weather_dict['timestamp']}")
            print(f"Temperature: {weather_dict['temperature']['value']}°{weather_dict['temperature']['unit'].upper()}")
            print(f"Rainfall: {weather_dict['rainfall']['value']} {weather_dict['rainfall']['unit']} ({weather_dict['rainfall']['period']})")
            print(f"Wind Speed: {weather_dict['wind_speed']['value']} {weather_dict['wind_speed']['unit']}")
            
            if 'humidity' in weather_dict:
                print(f"Humidity: {weather_dict['humidity']['value']}%")
            
            if 'pressure' in weather_dict:
                print(f"Pressure: {weather_dict['pressure']['value']} {weather_dict['pressure']['unit']}")
            
            if 'weather_description' in weather_dict:
                print(f"Weather: {weather_dict['weather_description']}")
            
            print(f"API Source: {weather_dict['api_source']}")
            print("="*60)
            
        else:
            print("Failed to fetch weather data for Visakhapatnam")
        
        logger.info("Weather API integration demo completed!")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise


if __name__ == "__main__":
    # Run the API demo when script is executed directly
    main()
