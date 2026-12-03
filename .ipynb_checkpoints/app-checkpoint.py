"""Solar Energy Output Forecaster - Streamlit app.

Files needed in the same folder:
  rf_v1_model.joblib   (weather -> power model)
  rf_1h_model.joblib   (1-hour-ahead forecasting model)
  prepared_1h.csv      (prepared data used for the replay mode)

Run with:  streamlit run app.py
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Solar Energy Output Forecaster", page_icon="☀️", layout="wide")


@st.cache_resource
def load_models():
    v1 = joblib.load("rf_v1_model.joblib")
    v2 = joblib.load("rf_1h_model.joblib")
    return v1, v2


@st.cache_data
def load_data():
    df = pd.read_csv("prepared_1h.csv", parse_dates=["DATE_TIME"])
    return df.set_index("DATE_TIME")


try:
    v1, v2 = load_models()
    df = load_data()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Put the model and CSV files in the same folder as app.py.")
    st.stop()

st.title("☀️ Solar Energy Output Forecaster")
st.caption(
    "BCA project · Random Forest models trained on 34 days of data "
    "from one solar plant in India (15-minute resolution)"
)

mode = st.sidebar.radio(
    "Choose a mode",
    ["Predict power from weather", "1-hour-ahead forecast (replay)"],
)

with st.sidebar.expander("Model performance (1 hour ahead)"):
    st.caption("Mean daytime MAE over 4 time-series cross-validation folds. Lower is better.")
    perf = pd.DataFrame(
        {"Model": ["Persistence", "Typical-day baseline", "Random Forest"],
         "MAE": [4685, 3155, 2815]}
    ).set_index("Model")
    st.table(perf)


def slider_for(col, label, container, step):
    lo = float(np.floor(df[col].min()))
    if col == "IRRADIATION":
        hi = float(np.ceil(df[col].max() * 10) / 10)   # about 1.3, not 2.0
    else:
        hi = float(np.ceil(df[col].max()))
    sunny = df.loc[df["IRRADIATION"] > 0.2, col].median()   # daytime defaults
    default = min(max(float(round(sunny, 2)), lo), hi)
    return container.slider(label, lo, hi, default, step)


# ---------------------------------------------------------------- Mode 1
if mode == "Predict power from weather":
    st.subheader("Predict plant power output from weather conditions")
    st.write("Set the conditions and the model estimates the plant's total AC power output.")

    c1, c2 = st.columns(2)
    irr = slider_for("IRRADIATION", "Irradiation", c1, 0.01)
    mod = slider_for("MODULE_TEMPERATURE", "Module temperature (°C)", c1, 0.5)
    amb = slider_for("AMBIENT_TEMPERATURE", "Ambient temperature (°C)", c2, 0.5)
    hour = c2.slider("Time of day (hour)", 0.0, 23.75, 12.0, 0.25)

    X = pd.DataFrame([[irr, mod, amb, hour]], columns=v1["features"])
    pred = max(float(v1["model"].predict(X)[0]), 0.0)

    st.metric("Predicted AC power (sum of all inverters, dataset units)", f"{pred:,.0f}")
    st.caption("This mode estimates output from conditions at the same moment. It is not a forecast.")

# ---------------------------------------------------------------- Mode 2
else:
    st.subheader("Replay: forecast power one hour ahead")
    st.write(
        "Pick a day and a time. The model sees only the information available at that moment "
        "(recent power, sunlight, temperatures, time of day) and forecasts power one hour later."
    )
    st.info(
        "This replay uses past data that the model was trained on, so it looks better than real-world "
        "performance. The honest, cross-validated results are in the project report."
    )

    days = sorted(set(df.index.date))
    day = st.selectbox("Day", days, index=len(days) // 2)
    day_df = df[df.index.date == day]
    times = list(day_df.index)

    t = st.select_slider(
        "Forecast made at (now)",
        options=times,
        value=times[len(times) // 2],
        format_func=lambda x: x.strftime("%H:%M"),
    )

    preds = np.clip(v2["model"].predict(day_df[v2["features"]]), 0, None)
    pos = times.index(t)

    now_power = float(day_df["AC_POWER"].iloc[pos])
    forecast = float(preds[pos])
    actual = float(day_df["target"].iloc[pos])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Power now", f"{now_power:,.0f}")
    c2.metric("Forecast for +1 hour", f"{forecast:,.0f}")
    c3.metric("Actual at +1 hour", f"{actual:,.0f}")
    c4.metric("Error", f"{forecast - actual:+,.0f}")

    chart = pd.DataFrame(
        {"Actual": day_df["target"].values, "Forecast": preds},
        index=day_df.index + pd.Timedelta(hours=1),
    )
    st.line_chart(chart, color=["#1f77b4", "#ff7f0e"])
    st.caption("The time axis shows the moment being forecast (forecast time + 1 hour).")

    daytime = ((day_df["target_hour"] >= 6) & (day_df["target_hour"] <= 18)).values
    if daytime.any():
        mae_day = float(np.mean(np.abs(day_df["target"].values[daytime] - preds[daytime])))
        st.caption(f"Mean absolute error on this day (daytime only): {mae_day:,.0f}")
