import streamlit as st
import pandas as pd

st.set_page_config(page_title="AI Traffic Analysis Dashboard")

st.title("🚦 AI Traffic Analysis Dashboard")

df = pd.read_csv("traffic_report.csv")

cars = int(df["Cars"][0])
motorcycles = int(df["Motorcycles"][0])
buses = int(df["Buses"][0])
trucks = int(df["Trucks"][0])

total = int(df["Total_Vehicles"][0])
vpm = float(df["Vehicles_Per_Minute"][0])

status = df["Traffic_Status"][0]

st.subheader("Traffic Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Vehicles", total)

with col2:
    st.metric("Vehicles / Minute", round(vpm, 2))

with col3:
    st.metric("Traffic Status", status)

st.subheader("Vehicle Counts")

st.dataframe(df)

chart_data = pd.DataFrame({
    "Vehicle Type": ["Cars", "Motorcycles", "Buses", "Trucks"],
    "Count": [cars, motorcycles, buses, trucks]
})

st.bar_chart(chart_data.set_index("Vehicle Type"))

st.subheader("Traffic Insights")

if status == "Heavy Traffic":
    st.error("Heavy traffic detected on the road.")
elif status == "Moderate Traffic":
    st.warning("Moderate traffic detected.")
else:
    st.success("Low traffic detected.")