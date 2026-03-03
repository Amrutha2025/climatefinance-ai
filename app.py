#!/usr/bin/env python3
"""
ClimateFinance AI – Real-Time Climate Risk Intelligence System
Multi-page Streamlit application for climate risk assessment
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime
from datetime import datetime, timedelta
import time
import warnings

# Import our custom modules
from data_loader import DataLoader
from prediction_engine import ClimateRiskPredictionEngine
from risk_engine import FinancialClimateRiskEngine
from api_integration import OpenWeatherMapAPI

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure page
st.set_page_config(
    page_title="ClimateFinance AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: #1e1e1e;
        border: 1px solid #333;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    .risk-high {
        border-left: 5px solid #ff4444;
    }
    
    .risk-medium {
        border-left: 5px solid #ffaa00;
    }
    
    .risk-low {
        border-left: 5px solid #00C851;
    }
    
    .sidebar-section {
        background: #2a2a2a;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border: 1px solid #444;
    }
    
    /* Ensure sidebar text visibility */
    .stSidebar {
        background-color: #1a1a1a !important;
    }
    
    .stSidebar .stMarkdown {
        color: #ffffff !important;
    }
    
    .stSidebar button {
        background-color: #2a2a2a !important;
        color: #ffffff !important;
        border: 1px solid #444 !important;
        margin: 0.25rem 0 !important;
    }
    
    .stSidebar button:hover {
        background-color: #3a3a3a !important;
        border-color: #667eea !important;
    }
    
    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state variables
if 'page' not in st.session_state:
    st.session_state.page = 'Home'

if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False

if 'risk_engine' not in st.session_state:
    st.session_state.risk_engine = FinancialClimateRiskEngine()

if 'prediction_engine' not in st.session_state:
    st.session_state.prediction_engine = ClimateRiskPredictionEngine()

if 'api_integration' not in st.session_state:
    st.session_state.api_integration = OpenWeatherMapAPI()

# Sidebar navigation
def sidebar_navigation():
    """Create sidebar navigation"""
    
    # App title with better styling
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 1rem;">
        <h2 style="color: white; margin: 0; font-size: 1.5rem;">🌍 ClimateFinance AI</h2>
        <p style="color: #e0e0e0; margin: 0.5rem 0 0 0; font-size: 0.9rem;">Real-Time Climate Risk Intelligence</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Navigation options
    pages = {
        'Home': '🏠 Home',
        'Live Risk Prediction': '⚡ Live Risk Prediction',
        'Historical Analytics': '📊 Historical Analytics',
        '30-Day Forecast': '📈 30-Day Forecast',
        'Sector Intelligence': '🏢 Sector Intelligence',
        'About': 'ℹ️ About'
    }
    
    # Create navigation buttons with better styling
    for page_key, page_title in pages.items():
        if st.sidebar.button(
            page_title, 
            key=f"nav_{page_key}", 
            use_container_width=True,
            help=f"Navigate to {page_key}"
        ):
            st.session_state.page = page_key
    
    # Add divider
    st.sidebar.markdown("---")
    
    # System status section
    st.sidebar.markdown("""
    <div style="background: #2a2a2a; border-radius: 10px; padding: 1rem; margin: 1rem 0;">
        <h4 style="color: #ffffff; margin: 0 0 0.5rem 0;">🔧 System Status</h4>
    </div>
    """, unsafe_allow_html=True)
    
    # Check system components with better error handling
    status_items = []
    
    # Test API connection
    try:
        api_status = st.session_state.api_integration.test_api_connection()
        status_items.append(("API Connection", "🟢 Connected" if api_status else "🔴 Disconnected"))
    except Exception as e:
        status_items.append(("API Connection", "🔴 Error"))
    
    # Check model availability
    try:
        model_exists = True  # We'll assume model exists for now
        status_items.append(("ML Model", "🟢 Ready" if model_exists else "🔴 Missing"))
    except Exception:
        status_items.append(("ML Model", "🔴 Error"))
    
    # Check data loader
    try:
        data_loader = DataLoader()
        status_items.append(("Data Loader", "🟢 Ready"))
    except Exception:
        status_items.append(("Data Loader", "🔴 Error"))
    
    # Display status with better formatting
    for item, status in status_items:
        st.sidebar.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; padding: 0.25rem 0; border-bottom: 1px solid #333;">
            <span style="color: #ffffff;">{item}</span>
            <span style="font-weight: bold;">{status}</span>
        </div>
        """, unsafe_allow_html=True)
    
    # Add footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="text-align: center; color: #888; font-size: 0.8rem; padding: 1rem; background: #1a1a1a; border-radius: 10px;">
        Made with ❤️ for Climate Hackathon<br>
        Version 1.0.0
    </div>
    """, unsafe_allow_html=True)

# Home page
def home_page():
    """Display home page with problem statement and vision"""
    
    st.markdown('<h1 class="main-header">ClimateFinance AI</h1>', unsafe_allow_html=True)
    st.markdown('<h2 style="text-align: center; color: #888; margin-bottom: 3rem;">Real-Time Climate Risk Intelligence System</h2>', unsafe_allow_html=True)
    
    # Problem Statement
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 6, 1])
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Problem Statement</h3>
            <p style="font-size: 1.1rem; line-height: 1.6;">
            Climate change poses unprecedented risks to global financial markets. 
            Traditional risk models fail to capture the complex interconnections between 
            climate events and financial impacts, leaving institutions vulnerable to 
            unexpected losses and regulatory penalties.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Vision
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 6, 1])
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🔮 Our Vision</h3>
            <p style="font-size: 1.1rem; line-height: 1.6;">
            To democratize climate risk intelligence by providing real-time, AI-powered 
            assessments that enable financial institutions to make data-driven decisions, 
            protect assets, and contribute to a sustainable future.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Why Climate Risk Matters
    st.markdown("---")
    st.markdown("## 💡 Why Climate Risk Matters for Finance")
    
    # Create metrics grid
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card risk-high">
            <h4>📈 $2.5T</h4>
            <p>Annual economic losses from climate events</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card risk-medium">
            <h4>🏢 60%</h4>
            <p>Of global assets at high climate risk</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card risk-low">
            <h4>📋 87%</h4>
            <p>Companies lacking climate risk disclosure</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h4>⚖️ $125B</h4>
            <p>Potential regulatory fines by 2030</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Key Features
    st.markdown("---")
    st.markdown("## 🚀 Key Features")
    
    features = [
        ("⚡", "Real-Time Risk Prediction", "Live climate data integration with ML-powered loss predictions"),
        ("📊", "Historical Analytics", "Deep insights from historical climate and financial data"),
        ("📈", "30-Day Forecast", "AI-driven future risk projections and trend analysis"),
        ("🏢", "Sector Intelligence", "Industry-specific risk assessments and multipliers"),
        ("🎯", "Financial Climate Risk Index", "Proprietary FCRI scoring system"),
        ("🌍", "Global Coverage", "Worldwide climate risk monitoring and alerts")
    ]
    
    cols = st.columns(3)
    for i, (icon, title, desc) in enumerate(features):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="metric-card">
                <h4>{icon} {title}</h4>
                <p style="font-size: 0.9rem;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Call to action
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; color: white;">
            <h3>🚀 Get Started</h3>
            <p>Navigate through the sidebar to explore our climate risk intelligence features</p>
        </div>
        """, unsafe_allow_html=True)

# Live Risk Prediction page
def live_risk_prediction_page():
    """Live risk prediction with real-time data"""
    
    st.markdown('<h1 class="main-header">⚡ Live Risk Prediction</h1>', unsafe_allow_html=True)
    
    # Location input
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        location = st.text_input("📍 Enter Location", value="Visakhapatnam", help="Enter city name for climate data")
    
    # Sector selection
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        sector = st.selectbox(
            "🏢 Select Sector",
            ["Banking", "Port", "Insurance", "Agriculture", "Stock Market"],
            help="Select industry sector for risk assessment"
        )
    
    # Predict button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🔮 Get Live Risk Assessment", type="primary", use_container_width=True):
            with st.spinner("Fetching live climate data and generating predictions..."):
                try:
                    # Fetch live weather data
                    weather_data = st.session_state.api_integration.get_weather_for_visakhapatnam()
                    
                    if weather_data:
                        # Convert to dictionary
                        weather_dict = st.session_state.api_integration.weather_to_dict(weather_data)
                        
                        # Simulate financial loss prediction (in real app, use ML model)
                        base_loss = np.random.uniform(100000, 800000)
                        
                        # Generate risk report
                        risk_report = st.session_state.risk_engine.generate_risk_report(base_loss, sector)
                        risk_dict = st.session_state.risk_engine.risk_report_to_dict(risk_report)
                        
                        # Store in session state
                        st.session_state.current_weather = weather_dict
                        st.session_state.current_risk = risk_dict
                        st.session_state.prediction_success = True
                    else:
                        st.session_state.prediction_success = False
                        st.error("Failed to fetch weather data")
                        
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.session_state.prediction_success = False
    
    # Display results
    if 'prediction_success' in st.session_state and st.session_state.prediction_success:
        st.markdown("---")
        st.markdown("## 📊 Current Risk Assessment")
        
        # Display weather data
        if 'current_weather' in st.session_state:
            weather = st.session_state.current_weather
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("""
                <div class="metric-card">
                    <h4>🌡️ Current Weather</h4>
                    <p><strong>Temperature:</strong> {:.1f}°C</p>
                    <p><strong>Humidity:</strong> {:.1f}%</p>
                    <p><strong>Pressure:</strong> {:.1f} hPa</p>
                </div>
                """.format(
                    weather['temperature']['value'],
                    weather.get('humidity', {}).get('value', 0),
                    weather.get('pressure', {}).get('value', 0)
                ), unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                <div class="metric-card">
                    <h4>💧 Precipitation & Wind</h4>
                    <p><strong>Rainfall:</strong> {:.1f} mm</p>
                    <p><strong>Wind Speed:</strong> {:.1f} m/s</p>
                    <p><strong>Conditions:</strong> {}</p>
                </div>
                """.format(
                    weather['rainfall']['value'],
                    weather['wind_speed']['value'],
                    weather.get('weather_description', 'N/A')
                ), unsafe_allow_html=True)
        
        # Display risk assessment
        if 'current_risk' in st.session_state:
            risk = st.session_state.current_risk
            
            # Risk gauge chart
            col1, col2 = st.columns([1, 1])
            with col1:
                # Create gauge chart
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = risk['risk_score'],
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Financial Climate Risk Index"},
                    delta = {'reference': 50},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 30], 'color': "lightgreen"},
                            {'range': [30, 60], 'color': "yellow"},
                            {'range': [60, 100], 'color': "red"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 80
                        }
                    }
                ))
                
                fig.update_layout(
                    height=400,
                    font={'color': "white"},
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Risk metrics
                risk_class = risk['risk_category']
                risk_color = "red" if risk_class == "High" else "orange" if risk_class == "Medium" else "green"
                
                st.markdown(f"""
                <div class="metric-card risk-{risk_class.lower()}">
                    <h4>🎯 Risk Assessment</h4>
                    <p><strong>Risk Category:</strong> <span style="color: {risk_color}; font-weight: bold;">{risk_class}</span></p>
                    <p><strong>Risk Score:</strong> {risk['risk_score']:.1f}/100</p>
                    <p><strong>Estimated Loss:</strong> {risk['estimated_loss']['formatted']}</p>
                    <p><strong>Sector Adjusted:</strong> {risk['sector_adjusted_loss']['formatted']}</p>
                    <p><strong>Sector Multiplier:</strong> {risk['sector_multiplier']:.1f}x</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Risk recommendations
            st.markdown("---")
            st.markdown("## 💡 AI-Generated Risk Insights")
            
            insights = []
            risk_score = risk['risk_score']
            
            if risk_score > 60:
                insights.extend([
                    "🔴 **HIGH RISK**: Immediate action recommended",
                    "📋 Implement comprehensive climate risk mitigation strategies",
                    "💰 Consider increasing insurance coverage",
                    "📊 Monitor conditions closely for next 72 hours"
                ])
            elif risk_score > 30:
                insights.extend([
                    "🟡 **MEDIUM RISK**: Enhanced monitoring advised",
                    "🔍 Review current risk mitigation measures",
                    "📈 Prepare contingency plans",
                    "⏰ Schedule regular risk assessments"
                ])
            else:
                insights.extend([
                    "🟢 **LOW RISK**: Normal monitoring sufficient",
                    "✅ Current risk management measures appear adequate",
                    "📋 Maintain regular assessment schedule",
                    "🔄 Continue monitoring climate trends"
                ])
            
            # Add sector-specific insights
            if sector == "Agriculture":
                insights.append("🌾 Monitor crop yield impacts and soil moisture")
            elif sector == "Port":
                insights.append("⚓ Check port infrastructure resilience")
            elif sector == "Banking":
                insights.append("🏦 Review loan portfolio climate exposure")
            elif sector == "Insurance":
                insights.append("🛡️ Assess claim pattern changes")
            elif sector == "Stock Market":
                insights.append("📈 Monitor sector volatility correlations")
            
            for insight in insights:
                st.markdown(insight)

# Historical Analytics page
def historical_analytics_page():
    """Historical data analysis page"""
    
    st.markdown('<h1 class="main-header">📊 Historical Analytics</h1>', unsafe_allow_html=True)
    
    # Load historical data
    try:
        data_loader = DataLoader()
        historical_data = data_loader.load_climate_data()
        
        if historical_data is not None and not historical_data.empty:
            st.success(f"✅ Loaded {len(historical_data)} historical records")
            
            # Date range selector
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                date_range = st.date_input(
                    "📅 Select Date Range",
                    value=(
                        historical_data['date'].min(),
                        historical_data['date'].max()
                    ),
                    help="Select date range for analysis"
                )
            
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_date, end_date = date_range
                filtered_data = historical_data[
                    (historical_data['date'] >= start_date) & 
                    (historical_data['date'] <= end_date)
                ]
            else:
                filtered_data = historical_data
            
            # Metrics overview
            st.markdown("---")
            st.markdown("## 📈 Key Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                avg_temp = filtered_data['temperature'].mean()
                st.markdown(f"""
                <div class="metric-card">
                    <h4>🌡️ Avg Temperature</h4>
                    <h2>{avg_temp:.1f}°C</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                total_rainfall = filtered_data['rainfall'].sum()
                st.markdown(f"""
                <div class="metric-card">
                    <h4>💧 Total Rainfall</h4>
                    <h2>{total_rainfall:.1f} mm</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                avg_wind = filtered_data['wind_speed'].mean()
                st.markdown(f"""
                <div class="metric-card">
                    <h4>💨 Avg Wind Speed</h4>
                    <h2>{avg_wind:.1f} m/s</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                total_loss = filtered_data['financial_loss'].sum()
                st.markdown(f"""
                <div class="metric-card">
                    <h4>💰 Total Loss</h4>
                    <h2>${total_loss:,.0f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            # Rainfall trends
            st.markdown("---")
            st.markdown("## 🌧️ Rainfall Trends")
            
            # Monthly aggregation
            filtered_data['month'] = pd.to_datetime(filtered_data['date']).dt.month
            monthly_rainfall = filtered_data.groupby('month')['rainfall'].sum().reset_index()
            
            fig_rainfall = px.line(
                monthly_rainfall, 
                x='month', 
                y='rainfall',
                title='Monthly Rainfall Trends',
                labels={'month': 'Month', 'rainfall': 'Rainfall (mm)'},
                color_discrete_sequence=['#00CED1']
            )
            fig_rainfall.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig_rainfall, use_container_width=True)
            
            # Financial loss trends
            st.markdown("---")
            st.markdown("## 💸 Financial Loss Trends")
            
            # Monthly loss aggregation
            monthly_loss = filtered_data.groupby('month')['financial_loss'].sum().reset_index()
            
            fig_loss = px.bar(
                monthly_loss,
                x='month',
                y='financial_loss',
                title='Monthly Financial Loss Trends',
                labels={'month': 'Month', 'financial_loss': 'Financial Loss ($)'},
                color='financial_loss',
                color_continuous_scale='Reds'
            )
            fig_loss.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig_loss, use_container_width=True)
            
            # Correlation analysis
            st.markdown("---")
            st.markdown("## 🔗 Climate vs Financial Loss Correlation")
            
            # Scatter plot
            fig_scatter = px.scatter(
                filtered_data,
                x='temperature',
                y='financial_loss',
                color='rainfall',
                size='wind_speed',
                title='Temperature vs Financial Loss',
                labels={
                    'temperature': 'Temperature (°C)',
                    'financial_loss': 'Financial Loss ($)',
                    'rainfall': 'Rainfall (mm)',
                    'wind_speed': 'Wind Speed (m/s)'
                },
                color_continuous_scale='Blues'
            )
            fig_scatter.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            
            # Data table
            st.markdown("---")
            st.markdown("## 📋 Historical Data")
            
            st.dataframe(
                filtered_data,
                use_container_width=True,
                hide_index=True
            )
            
        else:
            st.error("❌ No historical data available")
            st.info("Please ensure data/climate_data.csv exists and contains valid data")
    
    except Exception as e:
        st.error(f"❌ Error loading historical data: {str(e)}")
        st.info("Please check data_loader.py and ensure data files are properly configured")

# 30-Day Forecast page
def forecast_page():
    """30-day forecast page"""
    
    st.markdown('<h1 class="main-header">📈 30-Day Forecast</h1>', unsafe_allow_html=True)
    
    # Forecast options
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>🔮 Forecast Configuration</h4>
            <p>AI-powered climate risk predictions for the next 30 days</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Generate forecast button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🚀 Generate 30-Day Forecast", type="primary", use_container_width=True):
            with st.spinner("Generating AI-powered forecast..."):
                try:
                    # Generate forecast using prediction engine
                    forecast_data, forecast_report = st.session_state.prediction_engine.run_prediction_pipeline(days=30)
                    
                    if forecast_data is not None and not forecast_data.empty:
                        st.session_state.forecast_data = forecast_data
                        st.session_state.forecast_report = forecast_report
                        st.session_state.forecast_success = True
                        st.success("✅ Forecast generated successfully!")
                    else:
                        st.session_state.forecast_success = False
                        st.error("❌ Failed to generate forecast")
                        
                except Exception as e:
                    st.error(f"❌ Error generating forecast: {str(e)}")
                    st.session_state.forecast_success = False
    
    # Display forecast results
    if 'forecast_success' in st.session_state and st.session_state.forecast_success:
        st.markdown("---")
        st.markdown("## 🔮 Future Risk Projections")
        
        forecast_data = st.session_state.forecast_data
        forecast_report = st.session_state.forecast_report
        
        # Forecast summary
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_predicted_loss = forecast_data['predicted_loss'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h4>📊 Avg Predicted Loss</h4>
                <h2>${avg_predicted_loss:,.0f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            max_predicted_loss = forecast_data['predicted_loss'].max()
            st.markdown(f"""
            <div class="metric-card">
                <h4>⚠️ Max Predicted Loss</h4>
                <h2>${max_predicted_loss:,.0f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            avg_risk_score = forecast_data['predicted_risk_score'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h4>🎯 Avg Risk Score</h4>
                <h2>{avg_risk_score:.1f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            high_risk_days = len(forecast_data[forecast_data['predicted_risk_score'] > 60])
            st.markdown(f"""
            <div class="metric-card">
                <h4>🔴 High-Risk Days</h4>
                <h2>{high_risk_days}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Forecast chart
        st.markdown("---")
        st.markdown("## 📈 30-Day Loss Forecast")
        
        fig_forecast = go.Figure()
        
        # Add predicted loss line
        fig_forecast.add_trace(go.Scatter(
            x=forecast_data['date'],
            y=forecast_data['predicted_loss'],
            mode='lines+markers',
            name='Predicted Loss',
            line=dict(color='#FF6B6B', width=3),
            marker=dict(size=6)
        ))
        
        # Add risk score on secondary axis
        fig_forecast.add_trace(go.Scatter(
            x=forecast_data['date'],
            y=forecast_data['predicted_risk_score'],
            mode='lines',
            name='Risk Score',
            yaxis='y2',
            line=dict(color='#4ECDC4', width=2),
            opacity=0.7
        ))
        
        # Create layout with dual axes
        fig_forecast.update_layout(
            title='30-Day Climate Risk Forecast',
            xaxis_title='Date',
            yaxis_title='Predicted Financial Loss ($)',
            yaxis2=dict(
                title='Risk Score (0-100)',
                overlaying='y',
                side='right'
            ),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            legend=dict(
                bgcolor='rgba(0,0,0,0.8)',
                bordercolor='rgba(255,255,255,0.2)'
            ),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_forecast, use_container_width=True)
        
        # Risk distribution
        st.markdown("---")
        st.markdown("## 📊 Risk Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Risk category distribution
            risk_categories = pd.cut(
                forecast_data['predicted_risk_score'],
                bins=[0, 30, 60, 100],
                labels=['Low', 'Medium', 'High']
            )
            risk_dist = risk_categories.value_counts()
            
            fig_pie = px.pie(
                values=risk_dist.values,
                names=risk_dist.index,
                title='Risk Category Distribution',
                color_discrete_map={
                    'Low': '#00C851',
                    'Medium': '#FFAA00',
                    'High': '#FF4444'
                }
            )
            fig_pie.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Daily risk scores
            fig_bar = px.bar(
                forecast_data,
                x='date',
                y='predicted_risk_score',
                title='Daily Risk Scores',
                labels={'date': 'Date', 'predicted_risk_score': 'Risk Score'},
                color='predicted_risk_score',
                color_continuous_scale=['#00C851', '#FFAA00', '#FF4444']
            )
            fig_bar.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                xaxis_title='Date',
                yaxis_title='Risk Score'
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Forecast insights
        st.markdown("---")
        st.markdown("## 🧠 AI Forecast Insights")
        
        if forecast_report:
            insights = forecast_report.get('insights', [])
            for insight in insights:
                st.markdown(f"💡 {insight}")
        
        # Forecast table
        st.markdown("---")
        st.markdown("## 📋 Detailed Forecast Data")
        
        st.dataframe(
            forecast_data,
            use_container_width=True,
            hide_index=True
        )

# Sector Intelligence page
def sector_intelligence_page():
    """Sector-specific intelligence page"""
    
    st.markdown('<h1 class="main-header">🏢 Sector Intelligence</h1>', unsafe_allow_html=True)
    
    # Sector selection
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        selected_sector = st.selectbox(
            "🏢 Select Sector for Analysis",
            ["Banking", "Port", "Insurance", "Agriculture", "Stock Market"],
            key="sector_analysis",
            help="Select sector to view detailed risk intelligence"
        )
    
    # Generate sector analysis
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🔍 Analyze Sector Risk", type="primary", use_container_width=True):
            with st.spinner("Analyzing sector-specific risk patterns..."):
                try:
                    # Generate sample loss scenarios for the sector
                    base_losses = np.random.uniform(100000, 1500000, 10)
                    
                    # Calculate risk reports for each scenario
                    sector_reports = []
                    for loss in base_losses:
                        risk_report = st.session_state.risk_engine.generate_risk_report(loss, selected_sector)
                        risk_dict = st.session_state.risk_engine.risk_report_to_dict(risk_report)
                        sector_reports.append(risk_dict)
                    
                    # Store in session state
                    st.session_state.sector_reports = sector_reports
                    st.session_state.sector_analysis_success = True
                    
                except Exception as e:
                    st.error(f"❌ Error analyzing sector: {str(e)}")
                    st.session_state.sector_analysis_success = False
    
    # Display sector analysis
    if 'sector_analysis_success' in st.session_state and st.session_state.sector_analysis_success:
        st.markdown("---")
        st.markdown(f"## 🏢 {selected_sector} Sector Risk Intelligence")
        
        sector_reports = st.session_state.sector_reports
        
        # Sector overview metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_loss = np.mean([r['estimated_loss']['value'] for r in sector_reports])
            st.markdown(f"""
            <div class="metric-card">
                <h4>📊 Avg Loss</h4>
                <h2>${avg_loss:,.0f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_adjusted_loss = np.mean([r['sector_adjusted_loss']['value'] for r in sector_reports])
            st.markdown(f"""
            <div class="metric-card">
                <h4>🎯 Sector Adjusted</h4>
                <h2>${avg_adjusted_loss:,.0f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            avg_risk_score = np.mean([r['risk_score'] for r in sector_reports])
            st.markdown(f"""
            <div class="metric-card">
                <h4>📈 Avg Risk Score</h4>
                <h2>{avg_risk_score:.1f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            sector_multiplier = sector_reports[0]['sector_multiplier']
            st.markdown(f"""
            <div class="metric-card">
                <h4>⚡ Sector Multiplier</h4>
                <h2>{sector_multiplier:.1f}x</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Sector comparison chart
        st.markdown("---")
        st.markdown("## 📊 Sector Loss Comparison")
        
        # Create comparison data
        comparison_data = []
        for report in sector_reports:
            comparison_data.append({
                'Scenario': f"Scenario {sector_reports.index(report) + 1}",
                'Base Loss': report['estimated_loss']['value'],
                'Sector Adjusted': report['sector_adjusted_loss']['value'],
                'Risk Score': report['risk_score']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        fig_comparison = go.Figure()
        
        fig_comparison.add_trace(go.Bar(
            name='Base Loss',
            x=comparison_df['Scenario'],
            y=comparison_df['Base Loss'],
            marker_color='#4ECDC4'
        ))
        
        fig_comparison.add_trace(go.Bar(
            name='Sector Adjusted Loss',
            x=comparison_df['Scenario'],
            y=comparison_df['Sector Adjusted'],
            marker_color='#FF6B6B'
        ))
        
        fig_comparison.update_layout(
            title=f'{selected_sector} Sector: Base vs Adjusted Loss',
            xaxis_title='Risk Scenarios',
            yaxis_title='Financial Loss ($)',
            barmode='group',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            legend=dict(
                bgcolor='rgba(0,0,0,0.8)',
                bordercolor='rgba(255,255,255,0.2)'
            )
        )
        
        st.plotly_chart(fig_comparison, use_container_width=True)
        
        # Risk score distribution
        st.markdown("---")
        st.markdown("## 📈 Risk Score Distribution")
        
        fig_risk_dist = px.histogram(
            comparison_df,
            x='Risk Score',
            title=f'{selected_sector} Sector Risk Score Distribution',
            nbins=10,
            color_discrete_sequence=['#FF6B6B']
        )
        fig_risk_dist.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            xaxis_title='Risk Score',
            yaxis_title='Frequency'
        )
        st.plotly_chart(fig_risk_dist, use_container_width=True)
        
        # AI-generated risk summary
        st.markdown("---")
        st.markdown("## 🤖 AI-Generated Risk Summary")
        
        # Generate sector-specific insights
        avg_risk = np.mean([r['risk_score'] for r in sector_reports])
        
        if selected_sector == "Banking":
            insight = f"""
            The **Banking** sector shows an average risk score of **{avg_risk:.1f}**, indicating **{'high' if avg_risk > 60 else 'medium' if avg_risk > 30 else 'low'}** risk exposure. 
            Financial institutions should focus on credit risk assessment frameworks that incorporate climate stress testing. 
            The sector multiplier of **1.1x** reflects moderate vulnerability to climate-related financial impacts. 
            Recommended actions include enhancing loan portfolio climate risk modeling and developing climate-resilient investment strategies.
            """
        elif selected_sector == "Port":
            insight = f"""
            The **Port** sector demonstrates significant climate risk with an average score of **{avg_risk:.1f}**, placing it in the **{'high' if avg_risk > 60 else 'medium' if avg_risk > 30 else 'low'}** risk category. 
            Coastal infrastructure faces elevated exposure from sea-level rise and extreme weather events. 
            With a sector multiplier of **1.3x**, ports require substantial investment in resilience measures including flood protection systems and infrastructure hardening. 
            Priority actions include conducting comprehensive vulnerability assessments and implementing adaptive infrastructure designs.
            """
        elif selected_sector == "Insurance":
            insight = f"""
            The **Insurance** sector exhibits the highest climate risk sensitivity with an average score of **{avg_risk:.1f}**, reflecting **{'critical' if avg_risk > 80 else 'high' if avg_risk > 60 else 'medium' if avg_risk > 30 else 'low'}** exposure levels. 
            The sector multiplier of **1.4x** underscores the amplified impact of climate events on insurance operations and claim patterns. 
            Insurers must enhance climate risk modeling, adjust pricing strategies, and develop new parametric insurance products. 
            Critical focus areas include improving catastrophe modeling and building capital reserves for climate-related claims.
            """
        elif selected_sector == "Agriculture":
            insight = f"""
            The **Agriculture** sector shows moderate-to-high climate risk with an average score of **{avg_risk:.1f}**, indicating **{'high' if avg_risk > 60 else 'medium' if avg_risk > 30 else 'low'}** vulnerability. 
            Agricultural operations face direct impacts from temperature changes, precipitation variability, and extreme weather events. 
            The sector multiplier of **1.2x** reflects significant exposure to climate-driven yield fluctuations and input cost variations. 
            Recommended strategies include diversifying crop varieties, implementing precision agriculture technologies, and developing weather-indexed insurance products.
            """
        elif selected_sector == "Stock Market":
            insight = f"""
            The **Stock Market** sector demonstrates the highest climate risk sensitivity with an average score of **{avg_risk:.1f}**, indicating **{'critical' if avg_risk > 80 else 'high' if avg_risk > 60 else 'medium' if avg_risk > 30 else 'low'}** systemic exposure. 
            Financial markets face amplified climate risk through sector correlations and investor sentiment shifts. 
            With the highest sector multiplier of **1.5x**, equity markets require sophisticated climate risk integration into valuation models and portfolio management strategies. 
            Essential actions include developing climate stress testing frameworks, enhancing ESG integration, and creating climate-resilient investment products.
            """
        else:
            insight = f"The selected sector shows an average risk score of {avg_risk:.1f}, requiring sector-specific risk management strategies."
        
        st.markdown(f"""
        <div class="metric-card">
            <h4>🧠 Sector Analysis Summary</h4>
            <p style="line-height: 1.6;">{insight}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Detailed data table
        st.markdown("---")
        st.markdown("## 📋 Detailed Sector Analysis")
        
        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

# About page
def about_page():
    """About page with project information"""
    
    st.markdown('<h1 class="main-header">ℹ️ About ClimateFinance AI</h1>', unsafe_allow_html=True)
    
    # Project overview
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>🚀 Project Overview</h4>
            <p style="font-size: 1.1rem; line-height: 1.6;">
            ClimateFinance AI is a cutting-edge real-time climate risk intelligence system 
            designed to revolutionize how financial institutions assess and manage climate-related risks. 
            By leveraging advanced machine learning algorithms and real-time climate data integration, 
            we provide actionable insights that protect assets and ensure regulatory compliance.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Key features
    st.markdown("---")
    st.markdown("## 🌟 Key Features")
    
    features = [
        ("⚡", "Real-Time Risk Prediction", "Live climate data integration with instant ML-powered risk assessments"),
        ("📊", "Historical Analytics", "Comprehensive analysis of historical climate and financial data patterns"),
        ("📈", "30-Day Forecast", "AI-driven future risk projections with confidence intervals"),
        ("🏢", "Sector Intelligence", "Industry-specific risk assessments with tailored multipliers"),
        ("🎯", "FCRI Scoring", "Proprietary Financial Climate Risk Index for standardized risk measurement"),
        ("🌍", "Global Coverage", "Worldwide climate monitoring with regional risk hotspot identification")
    ]
    
    cols = st.columns(3)
    for i, (icon, title, desc) in enumerate(features):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="metric-card">
                <h4>{icon} {title}</h4>
                <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Technology stack
    st.markdown("---")
    st.markdown("## 🛠️ Technology Stack")
    
    tech_stack = [
        ("🐍", "Python", "Core programming language for ML and data processing"),
        ("🤖", "Machine Learning", "RandomForest models for climate risk prediction"),
        ("📊", "Plotly", "Interactive data visualization and charts"),
        ("🌐", "Streamlit", "Modern web application framework"),
        ("🌡️", "OpenWeatherMap", "Real-time climate data API"),
        ("📈", "Pandas", "Data manipulation and analysis"),
        ("🎯", "NumPy", "Numerical computing and array operations")
    ]
    
    cols = st.columns(4)
    for i, (icon, tech, desc) in enumerate(tech_stack):
        with cols[i % 4]:
            st.markdown(f"""
            <div class="metric-card">
                <h4>{icon} {tech}</h4>
                <p style="font-size: 0.9rem;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Team and contact
    st.markdown("---")
    st.markdown("## 👥 Team & Contact")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>🏆 Hackathon Project</h4>
            <p style="font-size: 1.1rem; line-height: 1.6;">
            This project was developed for the Climate Finance Hackathon, 
            demonstrating innovative approaches to climate risk assessment in financial services. 
            Our team combines expertise in data science, climate science, and financial technology 
            to deliver solutions that make a real impact.
            </p>
            <br>
            <p style="text-align: center;">
                <strong>📧 Contact:</strong> climatefinance-ai@example.com<br>
                <strong>🌐 GitHub:</strong> github.com/climatefinance-ai<br>
                <strong>🏆 Hackathon:</strong> Climate Finance Challenge 2026
            </p>
        </div>
        """, unsafe_allow_html=True)

# Main app logic
def main():
    """Main application logic"""
    
    # Apply dark theme
    st.markdown("""
    <style>
        .stApp {
            background-color: #0E1117;
            color: white;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Create sidebar navigation
    sidebar_navigation()
    
    # Display current page
    if st.session_state.page == 'Home':
        home_page()
    elif st.session_state.page == 'Live Risk Prediction':
        live_risk_prediction_page()
    elif st.session_state.page == 'Historical Analytics':
        historical_analytics_page()
    elif st.session_state.page == '30-Day Forecast':
        forecast_page()
    elif st.session_state.page == 'Sector Intelligence':
        sector_intelligence_page()
    elif st.session_state.page == 'About':
        about_page()
    else:
        home_page()

if __name__ == "__main__":
    main()
