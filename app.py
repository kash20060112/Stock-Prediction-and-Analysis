import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Stock Prediction & Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #1f77b4;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .success-text {
        color: #00a650;
        font-weight: bold;
    }
    .warning-text {
        color: #ff6b6b;
        font-weight: bold;
    }
    .indian-stock {
        background-color: #e8f5e8;
        border-left: 4px solid #28a745;
    }
    .us-stock {
        background-color: #e3f2fd;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# Dictionary of popular stocks with their symbols and display names
POPULAR_STOCKS = {
    "🇺🇸 US Stocks": {
        "Apple Inc. (AAPL)": "AAPL",
        "Microsoft Corporation (MSFT)": "MSFT",
        "Google (Alphabet) - Class C (GOOG)": "GOOG",
        "Google (Alphabet) - Class A (GOOGL)": "GOOGL",
        "Amazon.com Inc. (AMZN)": "AMZN",
        "Tesla Inc. (TSLA)": "TSLA",
        "Meta Platforms (META)": "META",
        "Netflix Inc. (NFLX)": "NFLX",
        "NVIDIA Corporation (NVDA)": "NVDA",
        "Johnson & Johnson (JNJ)": "JNJ",
        "JPMorgan Chase & Co. (JPM)": "JPM",
        "Visa Inc. (V)": "V"
    },
    "🇮🇳 Indian Stocks": {
        "Reliance Industries (RELIANCE.NS)": "RELIANCE.NS",
        "Tata Consultancy Services (TCS.NS)": "TCS.NS",
        "Infosys Ltd (INFY.NS)": "INFY.NS",
        "HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
        "ICICI Bank (ICICIBANK.NS)": "ICICIBANK.NS",
        "State Bank of India (SBIN.NS)": "SBIN.NS",
        "Bharti Airtel (BHARTIARTL.NS)": "BHARTIARTL.NS",
        "Hindustan Unilever (HINDUNILVR.NS)": "HINDUNILVR.NS",
        "ITC Ltd (ITC.NS)": "ITC.NS",
        "Larsen & Toubro (LT.NS)": "LT.NS",
        "Asian Paints (ASIANPAINT.NS)": "ASIANPAINT.NS",
        "Maruti Suzuki (MARUTI.NS)": "MARUTI.NS",
        "Sun Pharmaceutical (SUNPHARMA.NS)": "SUNPHARMA.NS",
        "Axis Bank (AXISBANK.NS)": "AXISBANK.NS",
        "Bajaj Finance (BAJFINANCE.NS)": "BAJFINANCE.NS",
        "Wipro Ltd (WIPRO.NS)": "WIPRO.NS",
        "HCL Technologies (HCLTECH.NS)": "HCLTECH.NS",
        "Kotak Mahindra Bank (KOTAKBANK.NS)": "KOTAKBANK.NS",
        "Mahindra & Mahindra (M&M.NS)": "M&M.NS",
        "Tata Motors (TATAMOTORS.NS)": "TATAMOTORS.NS"
    }
}

class StockAnalyzer:
    def __init__(self):
        self.stock_data = None
        self.stock_info = None
    
    def fetch_stock_data(self, symbol, period):
        """Fetch stock data from Yahoo Finance"""
        try:
            ticker = yf.Ticker(symbol)
            self.stock_data = ticker.history(period=period)
            self.stock_info = ticker.info
            
            # Check if data is empty
            if self.stock_data is None or self.stock_data.empty:
                st.error(f"No data found for symbol: {symbol}")
                return False
                
            return True
        except Exception as e:
            st.error(f"Error fetching data for {symbol}: {str(e)}")
            return False
    
    def calculate_technical_indicators(self):
        """Calculate basic technical indicators"""
        if self.stock_data is None or self.stock_data.empty:
            return
        
        # Simple Moving Averages
        self.stock_data['SMA_20'] = self.stock_data['Close'].rolling(window=20).mean()
        self.stock_data['SMA_50'] = self.stock_data['Close'].rolling(window=50).mean()
        
        # RSI
        delta = self.stock_data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        self.stock_data['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        self.stock_data['BB_Middle'] = self.stock_data['Close'].rolling(window=20).mean()
        bb_std = self.stock_data['Close'].rolling(window=20).std()
        self.stock_data['BB_Upper'] = self.stock_data['BB_Middle'] + (bb_std * 2)
        self.stock_data['BB_Lower'] = self.stock_data['BB_Middle'] - (bb_std * 2)
    
    def generate_predictions(self, prediction_days, future_days):
        """Generate simple price predictions using multiple methods"""
        if self.stock_data is None or self.stock_data.empty:
            return None, None, None
        
        # Ensure we have enough data for prediction
        if len(self.stock_data) < prediction_days:
            prediction_days = len(self.stock_data)
            
        if prediction_days < 2:
            return None, None, None
        
        recent_prices = self.stock_data['Close'].tail(prediction_days).values
        
        # Method 1: Linear Regression
        x = np.arange(len(recent_prices))
        slope, intercept = np.polyfit(x, recent_prices, 1)
        
        # Method 2: Moving Average based prediction
        ma_short = np.mean(recent_prices[-10:]) if len(recent_prices) >= 10 else np.mean(recent_prices)
        ma_long = np.mean(recent_prices[-30:]) if len(recent_prices) >= 30 else np.mean(recent_prices)
        ma_trend = ma_short - ma_long
        
        # Method 3: Price momentum
        price_momentum = (recent_prices[-1] - recent_prices[0]) / recent_prices[0]
        
        # Generate future dates
        last_date = self.stock_data.index[-1]
        future_dates = [last_date + timedelta(days=i) for i in range(1, future_days + 1)]
        
        # Generate predictions using weighted average of methods
        future_predictions_lr = []  # Linear Regression
        future_predictions_ma = []  # Moving Average
        future_predictions_combined = []  # Combined approach
        
        for i in range(future_days):
            # Linear regression prediction
            lr_pred = intercept + slope * (len(recent_prices) + i)
            
            # Moving average based prediction
            ma_pred = recent_prices[-1] + (ma_trend * (i + 1))
            
            # Combined prediction (weighted average)
            combined_pred = (lr_pred * 0.6) + (ma_pred * 0.3) + (recent_prices[-1] * (1 + price_momentum * 0.1))
            
            future_predictions_lr.append(max(lr_pred, 0))
            future_predictions_ma.append(max(ma_pred, 0))
            future_predictions_combined.append(max(combined_pred, 0))
        
        return future_dates, future_predictions_combined, future_predictions_lr
    
    def get_stock_summary(self):
        """Get summary information about the stock"""
        if self.stock_info is None or self.stock_data is None or self.stock_data.empty:
            return {}
        
        try:
            # Safe access to data with bounds checking
            if len(self.stock_data) == 0:
                return {}
                
            current_price = self.stock_data['Close'].iloc[-1]
            
            # Calculate price change safely
            if len(self.stock_data) > 1:
                prev_close = self.stock_data['Close'].iloc[-2]
                price_change = current_price - prev_close
                percent_change = (price_change / prev_close) * 100
            else:
                price_change = 0
                percent_change = 0
            
            # Calculate additional metrics
            if len(self.stock_data) >= 50:
                sma_50 = self.stock_data['SMA_50'].iloc[-1]
                price_vs_sma50 = ((current_price - sma_50) / sma_50) * 100
            else:
                price_vs_sma50 = 0
            
            # Get company name - handle special cases
            company_name = self.stock_info.get('longName', 'N/A')
            if 'GOOG' in [self.stock_info.get('symbol', '')]:
                company_name = "Alphabet Inc. (Google)"
            
            # Format currency based on stock type
            is_indian_stock = '.NS' in self.stock_info.get('symbol', '')
            currency_symbol = '₹' if is_indian_stock else '$'
            
            return {
                'current_price': current_price,
                'price_change': price_change,
                'percent_change': percent_change,
                'company_name': company_name,
                'sector': self.stock_info.get('sector', 'N/A'),
                'market_cap': self.stock_info.get('marketCap', 'N/A'),
                'pe_ratio': self.stock_info.get('trailingPE', 'N/A'),
                'volume': self.stock_data['Volume'].iloc[-1] if len(self.stock_data) > 0 else 0,
                'currency_symbol': currency_symbol,
                'is_indian_stock': is_indian_stock,
                'price_vs_sma50': price_vs_sma50,
                'fifty_two_week_high': self.stock_info.get('fiftyTwoWeekHigh', 'N/A'),
                'fifty_two_week_low': self.stock_info.get('fiftyTwoWeekLow', 'N/A')
            }
        except (IndexError, KeyError) as e:
            st.error(f"Error accessing stock data: {str(e)}")
            return {}

def main():
    # Main header
    st.markdown('<h1 class="main-header">📈 Global Stock Prediction & Analysis Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Initialize session state
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = StockAnalyzer()
    if 'analysis_done' not in st.session_state:
        st.session_state.analysis_done = False
    if 'selected_stock' not in st.session_state:
        st.session_state.selected_stock = "Microsoft Corporation (MSFT)"
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Stock category selection
        stock_category = st.radio(
            "Select Stock Category",
            options=["🇺🇸 US Stocks", "🇮🇳 Indian Stocks"],
            index=0
        )
        
        # Stock selection with dropdown based on category
        selected_display = st.selectbox(
            "Select Stock",
            options=list(POPULAR_STOCKS[stock_category].keys()),
            help="Choose from popular stocks or use custom symbol below"
        )
        
        # Get the symbol from the selected display name
        selected_symbol = POPULAR_STOCKS[stock_category][selected_display]
        
        # Custom symbol input (optional)
        custom_symbol = st.text_input("Or Enter Custom Stock Symbol", value="").upper()
        st.caption("For Indian stocks, add .NS suffix (e.g., RELIANCE.NS, TCS.NS)")
        
        # Use custom symbol if provided, otherwise use selected from dropdown
        if custom_symbol:
            symbol = custom_symbol
            st.info(f"Using custom symbol: {symbol}")
        else:
            symbol = selected_symbol
            st.info(f"Selected: {selected_display}")
        
        # Time period selection
        period = st.selectbox(
            "Select Time Period",
            options=["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
            index=3
        )
        
        # Analysis parameters
        st.subheader("Analysis Parameters")
        prediction_days = st.slider("Historical Days for Prediction", min_value=10, max_value=200, value=60)
        future_days = st.slider("Future Prediction Days", min_value=5, max_value=90, value=30)
        
        # Advanced settings
        with st.expander("Advanced Settings"):
            show_bollinger_bands = st.checkbox("Show Bollinger Bands", value=True)
            show_rsi = st.checkbox("Show RSI", value=True)
            prediction_confidence = st.slider("Prediction Confidence", min_value=0.5, max_value=0.95, value=0.7)
        
        # Analyze button
        if st.button("Analyze Stock", type="primary", use_container_width=True):
            if not symbol:
                st.error("Please enter or select a stock symbol")
                return
                
            with st.spinner("Fetching stock data and performing analysis..."):
                success = st.session_state.analyzer.fetch_stock_data(symbol, period)
                if success:
                    st.session_state.analyzer.calculate_technical_indicators()
                    st.session_state.analysis_done = True
                    st.session_state.selected_stock = selected_display if not custom_symbol else f"Custom ({symbol})"
                    st.success("Analysis completed successfully!")
                else:
                    st.session_state.analysis_done = False
                    st.error("Failed to analyze stock. Please check the symbol and try again.")
    
    # Main content area
    if st.session_state.analysis_done:
        analyzer = st.session_state.analyzer
        summary = analyzer.get_stock_summary()
        
        # Check if summary data is available
        if not summary:
            st.error("No data available for analysis. Please try a different stock symbol.")
            return
        
        # Display selected stock info with appropriate styling
        stock_style = "indian-stock" if summary.get('is_indian_stock', False) else "us-stock"
        country_flag = "🇮🇳" if summary.get('is_indian_stock', False) else "🇺🇸"
        
        st.markdown(f"""
        <div class='section-header {stock_style}'>
            {country_flag} Analysis for: {st.session_state.selected_stock}
        </div>
        """, unsafe_allow_html=True)
        
        # Stock summary metrics
        st.markdown('<div class="section-header">Stock Summary</div>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        currency_symbol = summary.get('currency_symbol', '$')
        
        with col1:
            st.metric(
                label="Current Price",
                value=f"{currency_symbol}{summary['current_price']:.2f}",
                delta=f"{currency_symbol}{summary['price_change']:.2f} ({summary['percent_change']:.2f}%)"
            )
        
        with col2:
            st.metric(
                label="Company",
                value=summary['company_name']
            )
        
        with col3:
            market_cap = summary['market_cap']
            if market_cap != 'N/A' and market_cap is not None:
                if market_cap > 1e12:
                    market_cap_str = f"{currency_symbol}{market_cap/1e12:.2f}T"
                elif market_cap > 1e9:
                    market_cap_str = f"{currency_symbol}{market_cap/1e9:.2f}B"
                else:
                    market_cap_str = f"{currency_symbol}{market_cap/1e6:.2f}M"
            else:
                market_cap_str = 'N/A'
            st.metric(label="Market Cap", value=market_cap_str)
        
        with col4:
            pe_ratio = summary['pe_ratio']
            pe_str = f"{pe_ratio:.2f}" if pe_ratio != 'N/A' and pe_ratio is not None else 'N/A'
            st.metric(label="P/E Ratio", value=pe_str)
        
        # Additional metrics row
        col5, col6, col7, col8 = st.columns(4)
        
        with col5:
            # Price vs SMA50
            price_vs_sma50 = summary.get('price_vs_sma50', 0)
            st.metric(
                label="Price vs SMA50",
                value=f"{price_vs_sma50:+.2f}%"
            )
        
        with col6:
            # 52 Week High
            week_high = summary.get('fifty_two_week_high', 'N/A')
            if week_high != 'N/A':
                high_str = f"{currency_symbol}{week_high:.2f}"
            else:
                high_str = 'N/A'
            st.metric(label="52 Week High", value=high_str)
        
        with col7:
            # 52 Week Low
            week_low = summary.get('fifty_two_week_low', 'N/A')
            if week_low != 'N/A':
                low_str = f"{currency_symbol}{week_low:.2f}"
            else:
                low_str = 'N/A'
            st.metric(label="52 Week Low", value=low_str)
        
        with col8:
            # Volume
            volume = summary.get('volume', 0)
            st.metric(label="Volume", value=f"{volume:,.0f}")
        
        # Price chart with technical indicators
        st.markdown('<div class="section-header">Technical Analysis Chart</div>', 
                   unsafe_allow_html=True)
        
        if analyzer.stock_data is not None and not analyzer.stock_data.empty:
            # Create subplots
            num_plots = 1
            if show_rsi:
                num_plots += 1
            
            fig = make_subplots(
                rows=num_plots, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.1,
                subplot_titles=['Price and Indicators'] + (['RSI'] if show_rsi else []),
                row_heights=[0.7, 0.3] if show_rsi else [1.0]
            )
            
            # Price and moving averages
            fig.add_trace(
                go.Scatter(x=analyzer.stock_data.index, y=analyzer.stock_data['Close'],
                          name='Close Price', line=dict(color='#1f77b4')),
                row=1, col=1
            )
            
            if 'SMA_20' in analyzer.stock_data.columns:
                fig.add_trace(
                    go.Scatter(x=analyzer.stock_data.index, y=analyzer.stock_data['SMA_20'],
                              name='SMA 20', line=dict(color='orange', dash='dash')),
                    row=1, col=1
                )
            
            if 'SMA_50' in analyzer.stock_data.columns:
                fig.add_trace(
                    go.Scatter(x=analyzer.stock_data.index, y=analyzer.stock_data['SMA_50'],
                              name='SMA 50', line=dict(color='red', dash='dash')),
                    row=1, col=1
                )
            
            # Bollinger Bands
            if show_bollinger_bands and 'BB_Upper' in analyzer.stock_data.columns:
                fig.add_trace(
                    go.Scatter(x=analyzer.stock_data.index, y=analyzer.stock_data['BB_Upper'],
                              name='BB Upper', line=dict(color='gray', dash='dot')),
                    row=1, col=1
                )
                fig.add_trace(
                    go.Scatter(x=analyzer.stock_data.index, y=analyzer.stock_data['BB_Lower'],
                              name='BB Lower', line=dict(color='gray', dash='dot'),
                              fill='tonexty'),
                    row=1, col=1
                )
            
            # RSI
            if show_rsi and 'RSI' in analyzer.stock_data.columns:
                fig.add_trace(
                    go.Scatter(x=analyzer.stock_data.index, y=analyzer.stock_data['RSI'],
                              name='RSI', line=dict(color='purple')),
                    row=2, col=1
                )
                
                # Add RSI reference lines
                fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
                fig.add_hline(y=50, line_dash="dot", line_color="gray", row=2, col=1)
            
            fig.update_layout(height=600, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        
        # Price predictions
        st.markdown('<div class="section-header">Price Predictions</div>', 
                   unsafe_allow_html=True)
        
        future_dates, future_prices, future_predictions_lr = analyzer.generate_predictions(prediction_days, future_days)
        
        if future_dates and future_prices:
            # Create prediction chart
            pred_fig = go.Figure()
            
            # Historical data
            pred_fig.add_trace(
                go.Scatter(x=analyzer.stock_data.index, y=analyzer.stock_data['Close'],
                          name='Historical Price', line=dict(color='#1f77b4'))
            )
            
            # Prediction data
            pred_fig.add_trace(
                go.Scatter(x=future_dates, y=future_prices,
                          name='Predicted Price', line=dict(color='red', dash='dash'))
            )
            
            # Add confidence interval
            current_std = np.std(analyzer.stock_data['Close'].tail(prediction_days))
            upper_band = [price + (current_std * prediction_confidence) for price in future_prices]
            lower_band = [max(price - (current_std * prediction_confidence), 0) for price in future_prices]
            
            pred_fig.add_trace(
                go.Scatter(x=future_dates + future_dates[::-1],
                          y=upper_band + lower_band[::-1],
                          fill='toself',
                          fillcolor='rgba(255,0,0,0.2)',
                          line=dict(color='rgba(255,255,255,0)'),
                          name='Confidence Interval')
            )
            
            pred_fig.update_layout(
                title=f"Stock Price Prediction for Next {future_days} Days",
                xaxis_title="Date",
                yaxis_title=f"Price ({currency_symbol})",
                height=500
            )
            
            st.plotly_chart(pred_fig, use_container_width=True)
            
            # Prediction summary
            current_price = summary['current_price']
            predicted_price = future_prices[-1]
            price_change_pred = predicted_price - current_price
            percent_change_pred = (price_change_pred / current_price) * 100
            
            st.markdown("### Prediction Summary")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"**Current Price:** {currency_symbol}{current_price:.2f}")
            
            with col2:
                st.markdown(f"**Predicted Price ({future_days} days):** {currency_symbol}{predicted_price:.2f}")
            
            with col3:
                change_class = "success-text" if price_change_pred > 0 else "warning-text"
                st.markdown(f"**Expected Change:** <span class='{change_class}'>{currency_symbol}{price_change_pred:.2f} ({percent_change_pred:.2f}%)</span>", 
                           unsafe_allow_html=True)
            
            with col4:
                # Investment recommendation
                if percent_change_pred > 10:
                    recommendation = "Strong Buy 🟢"
                elif percent_change_pred > 5:
                    recommendation = "Buy 🟡"
                elif percent_change_pred > -5:
                    recommendation = "Hold ⚪"
                elif percent_change_pred > -10:
                    recommendation = "Sell 🟠"
                else:
                    recommendation = "Strong Sell 🔴"
                
                st.markdown(f"**Recommendation:** {recommendation}")
            
            # Detailed prediction analysis
            with st.expander("Detailed Prediction Analysis"):
                st.write("**Prediction Methodology:**")
                st.write("- Combined linear regression and moving average analysis")
                st.write("- Historical price momentum consideration")
                st.write(f"- Confidence interval: ±{currency_symbol}{current_std * prediction_confidence:.2f}")
                
                # Show prediction table
                prediction_df = pd.DataFrame({
                    'Date': future_dates,
                    'Predicted Price': future_prices
                })
                prediction_df['Change %'] = ((prediction_df['Predicted Price'] - current_price) / current_price) * 100
                st.dataframe(prediction_df.style.format({
                    'Predicted Price': f'{currency_symbol}{{:.2f}}',
                    'Change %': '{:.2f}%'
                }))
        
        else:
            st.warning("Could not generate predictions. Not enough data available.")
        
        # Additional stock information
        st.markdown('<div class="section-header">Company & Financial Information</div>', 
                   unsafe_allow_html=True)
        
        if analyzer.stock_info:
            info_col1, info_col2 = st.columns(2)
            
            with info_col1:
                st.markdown("**Company Details:**")
                st.write(f"**Sector:** {analyzer.stock_info.get('sector', 'N/A')}")
                st.write(f"**Industry:** {analyzer.stock_info.get('industry', 'N/A')}")
                st.write(f"**Country:** {analyzer.stock_info.get('country', 'N/A')}")
                st.write(f"**Employees:** {analyzer.stock_info.get('fullTimeEmployees', 'N/A')}")
                st.write(f"**Website:** {analyzer.stock_info.get('website', 'N/A')}")
            
            with info_col2:
                st.markdown("**Financial Metrics:**")
                st.write(f"**Beta:** {analyzer.stock_info.get('beta', 'N/A')}")
                st.write(f"**Dividend Yield:** {analyzer.stock_info.get('dividendYield', 'N/A')}")
                st.write(f"**Profit Margin:** {analyzer.stock_info.get('profitMargins', 'N/A')}")
                st.write(f"**Revenue Growth:** {analyzer.stock_info.get('revenueGrowth', 'N/A')}")
                st.write(f"**Earnings Growth:** {analyzer.stock_info.get('earningsGrowth', 'N/A')}")
    
    else:
        # Welcome message when no analysis has been done
        st.markdown("""
        <div style='text-align: center; padding: 4rem 2rem; background-color: #f8f9fa; border-radius: 10px;'>
            <h2 style='color: #1f77b4; margin-bottom: 1rem;'>Welcome to Global Stock Analysis Dashboard</h2>
            <p style='font-size: 1.1rem; color: #555; max-width: 600px; margin: 0 auto 2rem;'>
                This dashboard provides comprehensive stock analysis for both US and Indian markets 
                including price charts, technical indicators, and AI-powered price predictions. 
                Select a stock category and company from the sidebar to get started.
            </p>
            <div style='display: inline-block; background-color: #e3f2fd; padding: 1rem 2rem; border-radius: 8px; margin: 0.5rem;'>
                <h4 style='color: #1f77b4; margin-bottom: 0.5rem;'>🇺🇸 US Stocks Available</h4>
                <p style='margin: 0;'>Apple, Microsoft, Google, Amazon, Tesla, Meta, Netflix, NVIDIA</p>
            </div>
            <div style='display: inline-block; background-color: #e8f5e8; padding: 1rem 2rem; border-radius: 8px; margin: 0.5rem;'>
                <h4 style='color: #28a745; margin-bottom: 0.5rem;'>🇮🇳 Indian Stocks Available</h4>
                <p style='margin: 0;'>Reliance, TCS, Infosys, HDFC Bank, ICICI Bank, and more!</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()