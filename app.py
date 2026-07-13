import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Set Page Config
st.set_page_config(page_title="Sales Analytics Dashboard", layout="wide")

# --- DATA LOADING ---
@st.cache_data
def load_data():
    # In a real scenario, load the full 9800 row dataset here
    # For Page 1 filters, we assume 'sales_data.csv' exists with columns from your screenshot
    sales_df = pd.read_csv('cleaned_sales.csv') 
    sales_df['Order Date'] = pd.to_datetime(sales_df['Order Date'])
    
    anomalies_df = pd.read_csv('anomalies.csv')
    anomalies_df['Order Date'] = pd.to_datetime(anomalies_df['Order Date'])
    
    clusters_df = pd.read_csv('clusters.csv')
    forecast_df = pd.read_csv('forecast_results.csv')
    
    return sales_df, anomalies_df, clusters_df, forecast_df

try:
    sales_df, anomalies_df, clusters_df, forecast_df = load_data()
except FileNotFoundError:
    st.error("Please ensure sales_data.csv, anomalies.csv, clusters.csv, and forecast_results.csv are in the folder.")
    st.stop()

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("Sales Navigation")
page = st.sidebar.radio("Go to", ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"])

# --- PAGE 1: SALES OVERVIEW ---
if page == "Sales Overview":
    st.title("📊 Sales Overview Dashboard")
    
    # Interactive Filters
    col1, col2 = st.columns(2)
    with col1:
        region_filter = st.multiselect("Select Region", options=sales_df['Region'].unique(), default=sales_df['Region'].unique())
    with col2:
        cat_filter = st.multiselect("Select Category", options=sales_df['Category'].unique(), default=sales_df['Category'].unique())
    
    filtered_df = sales_df[(sales_df['Region'].isin(region_filter)) & (sales_df['Category'].isin(cat_filter))]

    # 1. Total Sales by Year (Bar Chart)
    sales_by_year = filtered_df.groupby('Year')['Sales'].sum().reset_index()
    fig1 = px.bar(sales_by_year, x='Year', y='Sales', title="Total Sales by Year", color_discrete_sequence=['#636EFA'])
    st.plotly_chart(fig1, use_container_width=True)

    # 2. Monthly Sales Trend (Line Chart)
    # Creating a Month-Year column for sorting
    filtered_df['Month_Year'] = filtered_df['Order Date'].dt.to_period('M').astype(str)
    sales_trend = filtered_df.groupby('Month_Year')['Sales'].sum().reset_index()
    fig2 = px.line(sales_trend, x='Month_Year', y='Sales', title="Monthly Sales Trend", markers=True)
    st.plotly_chart(fig2, use_container_width=True)

# --- PAGE 2: FORECAST EXPLORER ---
elif page == "Forecast Explorer":
    st.title("📈 Forecast Explorer")
    
    col1, col2 = st.columns(2)
    with col1:
        view_selection = st.selectbox("View Forecast by:", ["Category", "Region"])
        item_selection = st.selectbox(f"Select {view_selection}:", sales_df[view_selection].unique())
    
    with col2:
        horizon = st.slider("Select Forecast Horizon (Months):", 1, 3, 1)

    # Identify Best Model (FB Prophet has lowest MAE in your data)
    best_model = forecast_df.loc[forecast_df['MAE'].idxmin()]
    
    st.subheader(f"Best Performing Model: {best_model['Model']}")
    
    # Display Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"{best_model['MAE']:,.2f}")
    m2.metric("RMSE", f"{best_model['RMSE']:,.2f}")
    m3.metric("MAPE (%)", f"{best_model['MAPE (%)']}%")

    # Display Forecast Table
    forecast_cols = [f"Forecast for Month {i}" for i in range(1, horizon + 1)]
    st.write(f"Forecast for the next {horizon} month(s):")
    st.dataframe(best_model[forecast_cols].to_frame().T)

# --- PAGE 3: ANOMALY REPORT ---
elif page == "Anomaly Report":
    st.title("⚠️ Anomaly Report")

    # Anomaly Chart
    fig3 = go.Figure()
    # Normal Data
    fig3.add_trace(go.Scatter(x=anomalies_df['Order Date'], y=anomalies_df['Sales'], mode='lines', name='Sales Trend'))
    # Anomalies
    anomalies_only = anomalies_df[anomalies_df['Anomaly_Z'] == True]
    fig3.add_trace(go.Scatter(x=anomalies_only['Order Date'], y=anomalies_only['Sales'], 
                             mode='markers', name='Anomaly', marker=dict(color='red', size=10)))
    
    fig3.update_layout(title="Sales Anomalies Detected (Z-Score Method)")
    st.plotly_chart(fig3, use_container_width=True)

    # Anomaly List Table
    st.subheader("Detected Anomaly Dates")
    st.table(anomalies_only[['Order Date', 'Sales', 'Z_Score']].sort_values(by='Order Date', ascending=False))

# --- PAGE 4: PRODUCT DEMAND SEGMENTS ---
elif page == "Product Demand Segments":
    st.title("🎯 Product Demand Segments")

    # Cluster Chart (Using PCA coordinates from clusters.csv)
    fig4 = px.scatter(clusters_df, x='PCA1', y='PCA2', color='Cluster Name', 
                     hover_data=['Sub-Category', 'Total_Sales'],
                     title="Sub-Category Demand Clusters (PCA Visualization)")
    st.plotly_chart(fig4, use_container_width=True)

    # Sub-Category Table
    st.subheader("Sub-Category Assignment")
    st.dataframe(clusters_df[['Sub-Category', 'Cluster Name', 'Total_Sales', 'Volatility']].sort_values(by='Cluster Name'), use_container_width=True)