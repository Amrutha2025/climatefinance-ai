# ClimateFinance AI – Real-Time Climate Risk Intelligence System

A cutting-edge Streamlit application that provides real-time climate risk intelligence for financial markets. This system integrates climate data, financial metrics, and machine learning models to assess and predict climate-related financial risks with our proprietary Financial Climate Risk Index (FCRI).

## 🌍 Project Overview

ClimateFinance AI is a hackathon-winning solution that addresses the critical need for climate risk assessment in financial institutions. By combining real-time weather data, advanced machine learning predictions, and sector-specific risk calculations, we provide actionable insights that protect assets and ensure regulatory compliance.

### Key Features
- **⚡ Real-Time Risk Prediction**: Live climate data integration with ML-powered loss predictions
- **📊 Historical Analytics**: Deep insights from historical climate and financial data patterns
- **📈 30-Day Forecast**: AI-driven future risk projections and trend analysis
- **🏢 Sector Intelligence**: Industry-specific risk assessments with tailored multipliers
- **🎯 Financial Climate Risk Index**: Proprietary FCRI scoring system for standardized risk measurement
- **🌍 Global Coverage**: Worldwide climate risk monitoring and alerts

## 🎯 Problem Statement

Climate change poses unprecedented risks to global financial markets, with annual economic losses exceeding $2.5 trillion. Traditional risk models fail to capture the complex interconnections between climate events and financial impacts, leaving institutions vulnerable to unexpected losses and regulatory penalties. 

**Key Challenges:**
- 60% of global assets are at high climate risk
- 87% of companies lack adequate climate risk disclosure
- Potential regulatory fines of $125B by 2030
- Lack of real-time, actionable risk intelligence

## 🔮 Our Vision

To democratize climate risk intelligence by providing real-time, AI-powered assessments that enable financial institutions to make data-driven decisions, protect assets, and contribute to a sustainable future.

## 🏗️ Architecture

```
climatefinance-ai/
├── app.py                 # Main Streamlit application
├── data_loader.py          # Data loading and preprocessing
├── model_training.py       # ML model training and evaluation
├── prediction_engine.py    # Real-time prediction service
├── api_integration.py      # External API integrations (OpenWeatherMap)
├── risk_engine.py         # Financial Climate Risk Index calculations
├── requirements.txt        # Python dependencies
├── data/
│   └── climate_data.csv  # Sample climate data
├── models/
│   └── model.pkl        # Trained ML model
└── README.md             # This file
```

### Core Components

1. **Data Layer**: Handles climate data loading, preprocessing, and API integration
2. **ML Layer**: Machine learning models for risk prediction and forecasting
3. **Risk Engine**: FCRI calculations with sector-specific multipliers
4. **Presentation Layer**: Streamlit web application with interactive visualizations

## 🚀 How to Run

### Prerequisites
- Python 3.8+
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd climatefinance-ai
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Train the ML model** (first time only)
```bash
python model_training.py
```

5. **Run the Streamlit application**
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 🚀 Deployment Steps

### Local Deployment
```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run app.py
```

### Cloud Deployment

#### Streamlit Cloud
```bash
# Install Streamlit CLI
pip install streamlit

# Deploy to Streamlit Cloud
streamlit run app.py --server.port 8501
```

#### Docker Deployment

**Option 1: Using Dockerfile**
```bash
# Build Docker image
docker build -t climatefinance-ai .

# Run container
docker run -p 8501:8501 \
  -e STREAMLIT_SERVER_PORT=8501 \
  -e STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  climatefinance-ai
```

**Option 2: Using Docker Compose (Recommended)**
```bash
# Build and run with docker-compose
docker-compose up --build

# Run in detached mode
docker-compose up -d --build

# Stop containers
docker-compose down

# View logs
docker-compose logs -f
```

**Option 3: Development with Docker**
```bash
# Interactive development container
docker run -it -p 8501:8501 \
  -v $(pwd):/app \
  climatefinance-ai /bin/bash

# Install dependencies in container
pip install -r requirements.txt

# Run the app
streamlit run app.py --server.port=8501 --server.address=0.0.0.0
```

**Option 3: Using Deployment Script (Easiest)**
```bash
# Make script executable (Linux/macOS)
chmod +x deploy.sh

# Deploy with one command
./deploy.sh deploy

# Other commands
./deploy.sh logs      # View logs
./deploy.sh stop      # Stop application
./deploy.sh cleanup   # Clean up containers
./deploy.sh help      # Show help
```

#### Docker Configuration Files

**Dockerfile Features:**
- ✅ **Python 3.9-slim** base image
- ✅ **System dependencies** (gcc, g++) for ML packages
- ✅ **Optimized caching** (copy requirements.txt first)
- ✅ **Health checks** with curl
- ✅ **Proper environment** variables
- ✅ **Port 8501** exposed

**docker-compose.yml Features:**
- ✅ **Service orchestration** with build and run
- ✅ **Volume mounting** for data persistence
- ✅ **Health monitoring** with automatic restart
- ✅ **Environment variables** for configuration
- ✅ **Port mapping** 8501:8501

#### Docker Deployment Steps

**Prerequisites:**
- Docker Desktop installed and running
- Sufficient disk space (2GB+ recommended)

**Step-by-Step:**
1. **Build the image:**
   ```bash
   docker build -t climatefinance-ai .
   ```

2. **Run the container:**
   ```bash
   docker run -d -p 8501:8501 --name climate-app climatefinance-ai
   ```

3. **Access the application:**
   - **Local**: http://localhost:8501
   - **Network**: http://[your-ip]:8501

4. **Monitor logs:**
   ```bash
   docker logs -f climate-app
   ```

#### Troubleshooting Docker Issues

**Port Already in Use:**
```bash
# Stop existing container
docker stop climate-app

# Remove container
docker rm climate-app

# Run on different port
docker run -d -p 8502:8501 --name climate-app climatefinance-ai
```

**Build Issues:**
```bash
# Clear Docker cache
docker system prune -f

# Rebuild without cache
docker build --no-cache -t climatefinance-ai .
```

**Volume Permissions:**
```bash
# Create data directory
mkdir -p data models

# Set permissions (Linux/macOS)
chmod 755 data models
```

#### Heroku Deployment
```bash
# Install Heroku CLI
# Create Procfile
echo "web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0" > Procfile

# Deploy to Heroku
heroku create your-app-name
git push heroku main
```

## 📊 Application Features

### 🏠 Home Page
- Problem statement and vision
- Climate risk impact statistics
- Key features showcase
- Call-to-action for exploration

### ⚡ Live Risk Prediction
- Real-time weather data fetching from OpenWeatherMap API
- ML-powered financial loss predictions
- Interactive FCRI gauge chart
- Sector-specific risk assessments
- AI-generated risk insights

### 📊 Historical Analytics
- Historical climate data analysis
- Rainfall and financial loss trends
- Climate vs financial loss correlation
- Interactive date range filtering
- Comprehensive data visualization

### 📈 30-Day Forecast
- AI-driven future risk projections
- Dual-axis forecast charts (loss + risk score)
- Risk distribution analysis
- High-risk day identification
- Forecast insights and recommendations

### 🏢 Sector Intelligence
- Industry-specific risk analysis
- Sector multiplier applications:
  - Port: 1.3x
  - Banking: 1.1x
  - Insurance: 1.4x
  - Agriculture: 1.2x
  - Stock Market: 1.5x
- Base vs sector-adjusted loss comparisons
- AI-generated sector-specific insights

### ℹ️ About Page
- Project overview and mission
- Technology stack details
- Team information
- Contact details

## 🧠 Machine Learning Models

### Financial Climate Risk Index (FCRI)
```
FCRI = (predicted_financial_loss / max_loss_threshold) × 100
```

### Risk Classification
- **Low Risk**: 0–30 FCRI score
- **Medium Risk**: 30–60 FCRI score  
- **High Risk**: 60–100 FCRI score

### Model Pipeline
1. **Data Collection**: Historical climate and financial data
2. **Feature Engineering**: Temperature, rainfall, wind speed, cyclone intensity
3. **Model Training**: RandomForestRegressor for financial loss prediction
4. **Risk Calculation**: FCRI scoring with sector multipliers
5. **Validation**: Model evaluation with R² and error metrics

## 🌐 API Integration

### OpenWeatherMap Integration
- Real-time weather data for Visakhapatnam
- Temperature, rainfall, wind speed extraction
- Structured data conversion
- Error handling and rate limiting

### Configuration
```python
# Set API key as environment variable
export OPENWEATHER_API_KEY="your_api_key_here"

# Or use config.json
{
    "openweathermap": {
        "api_key": "your_api_key_here"
    }
}
```

## 🎯 Risk Assessment Methodology

### Physical Risk Factors
- Temperature anomalies and trends
- Precipitation pattern changes
- Wind speed variations
- Extreme weather event frequency

### Financial Impact Assessment
- Direct loss estimation
- Sector-specific vulnerability
- Time-based risk projections
- Confidence interval calculations

### Sector Multipliers
Different industries face varying climate risk exposures:
- **Insurance**: Highest sensitivity (1.4x)
- **Stock Market**: Systemic risk amplification (1.5x)
- **Port**: Infrastructure vulnerability (1.3x)
- **Agriculture**: Direct climate exposure (1.2x)
- **Banking**: Moderate financial impact (1.1x)

## �️ Technology Stack

### Core Technologies
- **Python 3.8+**: Main programming language
- **Streamlit**: Web application framework
- **Plotly**: Interactive data visualization
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing

### Machine Learning
- **Scikit-learn**: RandomForestRegressor models
- **Joblib**: Model serialization and loading
- **NumPy**: Array operations and calculations

### Data & APIs
- **OpenWeatherMap**: Real-time climate data
- **Requests**: HTTP client for API calls
- **JSON**: Data serialization and parsing

### Development Tools
- **Git**: Version control
- **Python**: Virtual environments
- **pip**: Package management

## 📈 Performance Metrics

### Model Performance
- **R² Score**: Model fit accuracy
- **MAE/RMSE**: Prediction error metrics
- **Cross-validation**: Model robustness testing

### Application Performance
- **Response Time**: <2 seconds for risk calculations
- **Data Loading**: Efficient historical data processing
- **Memory Usage**: Optimized for large datasets
- **Error Handling**: Comprehensive exception management

## 🔧 Configuration

### Environment Variables
```bash
export OPENWEATHER_API_KEY="your_api_key"
export MAX_LOSS_THRESHOLD="1000000"
export LOG_LEVEL="INFO"
```

### Application Settings
```python
# In app.py
st.set_page_config(
    page_title="ClimateFinance AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)
```

## � Testing

### Run Application Tests
```bash
# Test individual components
python -c "from risk_engine import FinancialClimateRiskEngine; print('Risk engine OK')"
python -c "from api_integration import OpenWeatherMapAPI; print('API integration OK')"
python -c "from prediction_engine import ClimateRiskPredictionEngine; print('Prediction engine OK')"
```

### Integration Testing
```bash
# Test full pipeline
python -c "
from risk_engine import FinancialClimateRiskEngine
from api_integration import OpenWeatherMapAPI

# Test complete workflow
risk_engine = FinancialClimateRiskEngine()
api = OpenWeatherMapAPI()
weather = api.get_weather_for_visakhapatnam()
risk_report = risk_engine.generate_risk_report(500000, 'Banking')
print('Integration test passed')
"
```

## 🚨 Troubleshooting

### Common Issues

**Q: Application fails to start**
```bash
# Check Python version
python --version  # Should be 3.8+

# Install dependencies
pip install -r requirements.txt --upgrade
```

**Q: API integration not working**
```bash
# Check API key
echo $OPENWEATHER_API_KEY

# Test API connection
python -c "
from api_integration import OpenWeatherMapAPI
api = OpenWeatherMapAPI()
print(api.test_api_connection())
"
```

**Q: Model loading errors**
```bash
# Train model if not exists
python model_training.py

# Check model file
ls -la models/model.pkl
```

**Q: Streamlit display issues**
```bash
# Clear cache
streamlit cache clear

# Restart with specific port
streamlit run app.py --server.port 8501
```

### Performance Optimization
- Use virtual environment for dependency isolation
- Clear Streamlit cache if experiencing issues
- Ensure sufficient memory for large datasets
- Monitor API rate limits for external calls

## 🗺️ Roadmap

### Upcoming Features
- [ ] Multi-city risk comparison
- [ ] Advanced ensemble models
- [ ] Real-time alert system
- [ ] Portfolio-level risk aggregation
- [ ] Mobile-responsive design improvements
- [ ] Export functionality (PDF, Excel)
- [ ] User authentication and profiles
- [ ] Advanced analytics dashboard

### Version History
- **v1.0.0**: Initial release with core FCRI functionality
- **v1.1.0**: Enhanced UI and sector intelligence
- **v1.2.0**: Historical analytics and forecasting
- **v2.0.0**: Advanced ML models and real-time features

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support & Contact

### Documentation
- **Application Guide**: This README file
- **Code Documentation**: Inline docstrings and comments
- **API Documentation**: OpenWeatherMap API docs

### Get Help
- **GitHub Issues**: Report bugs and feature requests
- **Email**: climatefinance-ai@example.com
- **Hackathon**: Climate Finance Challenge 2026

### Contributing
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

**ClimateFinance AI** - Empowering financial institutions with actionable climate risk intelligence.

*Built with ❤️ for the Climate Finance Hackathon 2026*
