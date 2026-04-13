import streamlit as st
import pickle
import pandas as pd
import numpy as np
from scipy.special import inv_boxcox

# Load files
model = pickle.load(open("xgb_model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
lam = pickle.load(open("lambda.pkl", "rb"))

st.set_page_config(page_title="Cars24 Price Predictor", layout="centered")

st.title("🚗 Cars24 Price Predictor")
st.markdown("Predict the resale value of your car instantly")



col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Year", 1991, 2018, 2018)
    km_driven = st.number_input("KM Driven", 5000, 200000, 50000)
    mileage = st.number_input("Mileage (kmpl)",11.36, 28.40, 18.0)
    engine = st.number_input("Engine (cc)", 624, 2999, 1200)

with col2:
    power = st.number_input("Max Power (bhp)", 3.34, 177.6, 80.0)
    torque = st.number_input("Torque (Nm)", 50.0, 360.0, 120.0)
    seats = st.selectbox("Seats", [ 4, 5, 6, 7, 8, 9, 10])

fuel = st.selectbox("Fuel Type", ["Diesel", "Petrol", "CNG", "LPG"])
seller = st.selectbox("Seller Type", ["Individual", "Dealer", "Trustmark Dealer"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
owner = st.selectbox("Owner", ["First Owner", "Second Owner", "Third Owner","Fourth & Above Owner", "Test Drive Car"])


brand_list = sorted([col.replace("brand_", "") for col in columns if "brand_" in col])
brand = st.selectbox("Brand", brand_list)



if st.button("Predict Price"):

    input_dict = {col: 0 for col in columns}

    
    input_dict["year"] = year
    # Convert year → car_age
    car_age = 2026 - year
    input_dict["car_age"] = car_age
    input_dict["km_driven"] = km_driven
    input_dict["mileage_kmpl"] = mileage
    input_dict["engine_cc"] = engine
    input_dict["max_power_bhp"] = power
    input_dict["torque_nm"] = torque
    input_dict["seats"] = seats

    # One-hot encoding
    def safe_set(col_name):
        if col_name in input_dict:
            input_dict[col_name] = 1

    safe_set(f"fuel_{fuel}")
    safe_set(f"seller_type_{seller}")
    safe_set(f"transmission_{transmission}")
    safe_set(f"owner_{owner}")
    safe_set(f"brand_{brand}")

    input_df = pd.DataFrame([input_dict])

    # Scale
    num_cols = ['car_age', 'km_driven', 'mileage_kmpl', 'engine_cc',
                'max_power_bhp', 'torque_nm', 'seats']

    input_df[num_cols] = scaler.transform(input_df[num_cols])

    # Predict
    pred = model.predict(input_df)

    # Reverse BoxCox
    final_price = inv_boxcox(pred, lam)

    st.success(f"💰 Estimated Price: ₹ {int(final_price[0]):,}")