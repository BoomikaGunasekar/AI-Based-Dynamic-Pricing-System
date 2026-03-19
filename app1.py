import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns

# ----------------------
# Page Config
# ----------------------
st.set_page_config(page_title="AI Driven Dynamic Pricing System", layout="wide")
st.markdown("<h1 style='text-align: center; color: #4B0082; font-family:verdana;'>🚀  Intelligent AI-Based Pricing Optimization and Decision Support System</h1>", unsafe_allow_html=True)

# ----------------------
# Sidebar: Dataset Upload
# ----------------------
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if 'Product' not in df.columns:
        st.error("Your CSV must have a 'Product' column with product names.")
    else:
        # ----------------------
        # Numeric Columns
        # ----------------------
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(numeric_cols) < 2:
            st.error("Dataset must contain at least 2 numeric columns for regression.")
        else:
            st.sidebar.subheader("Select Columns")
            target_column = st.sidebar.selectbox("Your Price (Target Y)", numeric_cols)
            competitor_column = st.sidebar.selectbox("Competitor Price", numeric_cols)
            feature_columns = [col for col in numeric_cols if col not in [target_column, competitor_column]]
            selected_features = st.sidebar.multiselect("Features for AI Prediction", feature_columns, default=feature_columns)

            if len(selected_features) == 0:
                st.warning("Please select at least one feature column.")
            else:
                # ----------------------
                # Train AI Model
                # ----------------------
                X = df[selected_features]
                y = df[target_column]
                model = LinearRegression()
                model.fit(X, y)

                # AI Price Prediction
                df["AI_Price"] = model.predict(X)

                # ------------------------
                # Ensure all AI prices are non-negative with minimum floor
                # ------------------------
                min_floor = 0.01
                df["AI_Price"] = df["AI_Price"].apply(lambda x: x if x >= min_floor else min_floor)

                # ----------------------
                # Product Filter
                # ----------------------
                st.sidebar.subheader("Filters")
                product_filter = st.sidebar.multiselect("Select Products", df['Product'].unique(), default=df['Product'].unique())
                filtered_df = df[df['Product'].isin(product_filter)]

                # ----------------------
                # Tabs for BI Dashboard
                # ----------------------
                tabs = st.tabs(["📊 Dataset & KPI Grid", "📈 Price Charts", "🍩 Distribution Charts", "🔮 Forecast & Boxplots"])

                # ----------------------
                # Tab 1: Dataset + KPI Grid
                # ----------------------
                with tabs[0]:
                    st.subheader("Filtered Dataset with AI Price")
                    st.dataframe(filtered_df.style.highlight_max(subset=["AI_Price"], color='#90ee90')
                                                 .highlight_min(subset=[competitor_column], color='#ffcccb'))

                    st.subheader("🌟 Product-wise KPI Cards")
                    for i in range(0, len(filtered_df), 3):
                        cols = st.columns(3)
                        for j, col in enumerate(cols):
                            if i + j < len(filtered_df):
                                row = filtered_df.iloc[i+j]
                                col.markdown(f"""
                                    <div style="background:linear-gradient(135deg, #ff7f0e, #f0f8ff);
                                                padding:15px; border-radius:12px; text-align:center; margin-bottom:10px; 
                                                box-shadow:2px 2px 10px rgba(0,0,0,0.2);">
                                        <h3 style="color:#4B0082;">{row['Product']}</h3>
                                        <p>💎 <b>Your Price:</b> {row[target_column]:.2f}</p>
                                        <p>🤖 <b>AI Price:</b> {row['AI_Price']:.2f}</p>
                                        <p style="background-color:#ffcccb; padding:5px; border-radius:5px;">🏷️ <b>Competitor Price:</b> {row[competitor_column]:.2f}</p>
                                    </div>
                                """, unsafe_allow_html=True)

                # ----------------------
                # Tab 2: Clustered & Stacked Bar + Area
                # ----------------------
                with tabs[1]:
                    st.subheader("Clustered & Stacked Bar Charts")
                    products = filtered_df['Product'].tolist()
                    width = 0.25
                    x = np.arange(len(products))

                    # Clustered Bar
                    fig, ax = plt.subplots(figsize=(12,6))
                    ax.bar(x - width, filtered_df[target_column], width=width, label="Your Price", color='#1f77b4')
                    ax.bar(x, filtered_df["AI_Price"], width=width, label="AI Price", color='#ff7f0e')
                    ax.bar(x + width, filtered_df[competitor_column], width=width, label="Competitor Price", color='#2ca02c')
                    ax.set_xticks(x)
                    ax.set_xticklabels(products, rotation=45, ha='right')
                    ax.set_xlabel("Products")
                    ax.set_ylabel("Price")
                    ax.set_title("Price Comparison Across Products", fontsize=14, color='#4B0082')
                    ax.legend()
                    st.pyplot(fig)

                    # Stacked Bar
                    st.subheader("Stacked Bar Chart")
                    fig2, ax2 = plt.subplots(figsize=(12,6))
                    ax2.bar(products, filtered_df[target_column], label="Your Price", color='#1f77b4')
                    ax2.bar(products, filtered_df["AI_Price"], bottom=filtered_df[target_column], label="AI Price", color='#ff7f0e')
                    ax2.bar(products, filtered_df[competitor_column], bottom=filtered_df[target_column]+filtered_df["AI_Price"], label="Competitor Price", color='#2ca02c')
                    ax2.set_ylabel("Total Price")
                    ax2.set_title("Stacked Price Contribution", fontsize=14, color='#4B0082')
                    ax2.legend()
                    st.pyplot(fig2)

                    # Area Chart
                    st.subheader("Area Chart: Price Trends")
                    fig3, ax3 = plt.subplots(figsize=(12,5))
                    ax3.fill_between(products, filtered_df[target_column], color='#1f77b4', alpha=0.3, label="Your Price")
                    ax3.fill_between(products, filtered_df["AI_Price"], color='#ff7f0e', alpha=0.3, label="AI Price")
                    ax3.fill_between(products, filtered_df[competitor_column], color='#2ca02c', alpha=0.3, label="Competitor Price")
                    ax3.set_xlabel("Products")
                    ax3.set_ylabel("Price")
                    ax3.set_title("Area Chart: Price Trends", fontsize=14, color='#4B0082')
                    ax3.legend()
                    st.pyplot(fig3)

                # ----------------------
                # Tab 3: Pie / Donut / Heatmap
                # ----------------------
                with tabs[2]:
                    st.subheader("Pie / Donut Charts for Price Distribution")
                    for col_name in [target_column, "AI_Price", competitor_column]:
                        st.markdown(f"**{col_name} Distribution**")
                        fig, ax = plt.subplots(figsize=(6,6))
                        ax.pie(filtered_df[col_name], labels=filtered_df['Product'], autopct='%1.1f%%', colors=plt.cm.tab20.colors)
                        st.pyplot(fig)

                    st.subheader("Price Heatmap")
                    fig, ax = plt.subplots(figsize=(12,6))
                    sns.heatmap(filtered_df[[target_column,"AI_Price",competitor_column]].T, annot=True, fmt=".2f", cmap="YlGnBu", cbar=True)
                    ax.set_xticklabels(filtered_df['Product'], rotation=45)
                    ax.set_yticklabels(["Your Price","AI Price","Competitor Price"], rotation=0)
                    st.pyplot(fig)

                # ----------------------
                # Tab 4: Forecast & Boxplots
                # ----------------------
                with tabs[3]:
                    st.subheader("AI Price Forecast (Next 5 Points)")
                    time_index = np.arange(len(filtered_df)).reshape(-1,1)
                    forecast_model = LinearRegression()
                    forecast_model.fit(time_index, filtered_df["AI_Price"])
                    future_time = np.arange(len(filtered_df), len(filtered_df)+5).reshape(-1,1)
                    future_values = forecast_model.predict(future_time)

                    # Ensure non-negative future
                    future_values = [v if v >= min_floor else min_floor for v in future_values]

                    forecast_df = pd.DataFrame({
                        "Future Index": range(len(filtered_df)+1, len(filtered_df)+6),
                        "Predicted AI Price": future_values
                    })
                    st.dataframe(forecast_df)

                    fig, ax = plt.subplots(figsize=(8,5))
                    ax.plot(range(len(filtered_df)), filtered_df["AI_Price"], label="AI Price (Existing)", color='#ff7f0e')
                    ax.plot(forecast_df["Future Index"], forecast_df["Predicted AI Price"], marker='o', linestyle='--', color='#2ca02c', label="Forecast")
                    ax.set_xlabel("Index")
                    ax.set_ylabel("AI Price")
                    ax.set_title("Forecast Trend", fontsize=14, color='#4B0082')
                    ax.legend()
                    st.pyplot(fig)

                    st.subheader("Boxplot of Prices")
                    fig, ax = plt.subplots(figsize=(10,6))
                    sns.boxplot(data=filtered_df[[target_column,"AI_Price",competitor_column]], palette=['#1f77b4','#ff7f0e','#2ca02c'])
                    ax.set_xticklabels(["Your Price","AI Price","Competitor Price"])
                    st.pyplot(fig)

else:
    st.info("Upload a dataset to begin analysis.")
