"""Solar Power Forecaster - a friendly Streamlit app.

Files needed in the same folder:
  rf_v1_model.joblib   (weather -> power model)
  rf_1h_model.joblib   (1-hour-ahead forecasting model)
  prepared_1h.csv      (prepared data used for the replay)
Optional (the notebook creates them; the app has built-in fallbacks):
  horizon_results.csv, cv_results_1h.csv

Run with:  streamlit run app.py
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Solar Power Forecaster",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BLUE = "#4DA3FF"
ORANGE = "#FF9F43"
GREY = "#8b949e"

# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------
st.markdown(
    """
<style>
.hero { padding: 1.7rem 1.9rem; border-radius: 18px; margin-bottom: 1.1rem;
        background: linear-gradient(135deg, #ff9d2e 0%, #ff6b3d 48%, #7b4bd8 100%); }
.hero h1 { margin: 0 0 .35rem 0; font-size: 2.2rem; color: #ffffff; }
.hero p { margin: 0; font-size: 1.08rem; color: #ffffff; opacity: .96; }
.card { padding: 1rem 1.1rem; border-radius: 14px; height: 100%;
        border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.08); }
.card h4 { margin: 0 0 .35rem 0; }
.card p { margin: 0; font-size: .95rem; opacity: .9; }
.big-number { font-size: 2.9rem; font-weight: 700; line-height: 1.1; }
.pill { display: inline-block; padding: .22rem .75rem; border-radius: 999px;
        background: rgba(255,159,67,.2); font-size: .92rem; margin-top: .3rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
@st.cache_resource
def load_models():
    v1 = joblib.load("rf_v1_model.joblib")
    v2 = joblib.load("rf_1h_model.joblib")
    return v1, v2


@st.cache_data
def load_data():
    df = pd.read_csv("prepared_1h.csv", parse_dates=["DATE_TIME"])
    return df.set_index("DATE_TIME")


RESULT_COLS = ["Persistence MAE", "Typical-day MAE", "Random Forest MAE"]
FRIENDLY = {
    "Persistence MAE": "Simple guess: same as now",
    "Typical-day MAE": "Typical-day average",
    "Random Forest MAE": "This app's model",
}


@st.cache_data
def load_results():
    # uses the tables saved by the notebook when they exist, otherwise the values from the project report
    try:
        horizon = pd.read_csv("horizon_results.csv", index_col=0)[RESULT_COLS]
    except Exception:
        horizon = pd.DataFrame(
            {
                "Persistence MAE": [2199.9, 4413.0, 8405.3, 11714.4, 3596.4],
                "Typical-day MAE": [3001.2, 2960.6, 2927.0, 2809.8, 2950.6],
                "Random Forest MAE": [1994.0, 2608.2, 3083.1, 3116.3, 3175.6],
            },
            index=["15 min", "1 hour", "3 hours", "6 hours", "1 day"],
        )
    try:
        means = pd.read_csv("cv_results_1h.csv", index_col=0)[RESULT_COLS].mean()
    except Exception:
        means = pd.Series({"Persistence MAE": 4684.8, "Typical-day MAE": 3154.6, "Random Forest MAE": 2815.2})
    return horizon, means


try:
    v1, v2 = load_models()
    df = load_data()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Put the model and CSV files in the same folder as app.py.")
    st.stop()

PLANT_MAX = float(df["AC_POWER"].max())   # highest plant output seen in the data


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=GREY)
    ax.xaxis.label.set_color(GREY)
    ax.yaxis.label.set_color(GREY)
    ax.title.set_color(GREY)
    ax.grid(axis="y", alpha=0.25)
    ax.set_facecolor((0, 0, 0, 0))


def new_figure(width=10, height=3.6):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor((0, 0, 0, 0))
    style_axes(ax)
    return fig, ax


def legend(ax):
    leg = ax.legend(frameon=False)
    for text in leg.get_texts():
        text.set_color(GREY)


def pct_text(x):
    return "less than 1%" if x < 1 else f"about {x:.0f}%"


def level_text(pct):
    if pct < 3:
        return "🌙 Almost nothing", "The plant is practically switched off: it is night, or there is almost no sun."
    if pct < 25:
        return "🌥️ Low", "The plant is producing only a little electricity."
    if pct < 55:
        return "🌤️ Moderate", "The plant is producing a fair amount of electricity."
    if pct < 85:
        return "☀️ High", "The plant is producing a lot of electricity."
    return "🔆 Near its best", "The plant is working close to its best recorded output."


def ranges():
    out = {}
    for col in ("IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"):
        if col == "IRRADIATION":
            out[col] = (0.0, float(np.ceil(df[col].max() * 10) / 10))
        else:
            out[col] = (float(np.floor(df[col].min())), float(np.ceil(df[col].max())))
    return out


RANGES = ranges()
CLOCKS = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]


@st.cache_data
def make_presets():
    # typical conditions for a few moments of the day, taken from the real data
    hour = np.asarray(df.index.hour + df.index.minute / 60, dtype=float)
    irr = df["IRRADIATION"].values

    def pick(mask, fallback):
        sub = df[np.asarray(mask)]
        if len(sub) < 5:
            return fallback
        return (
            float(sub["IRRADIATION"].median()),
            float(sub["MODULE_TEMPERATURE"].median()),
            float(sub["AMBIENT_TEMPERATURE"].median()),
        )

    def clip(vals):
        i, m, a = vals
        i = min(max(round(i, 2), RANGES["IRRADIATION"][0]), RANGES["IRRADIATION"][1])
        m = min(max(round(m, 1), RANGES["MODULE_TEMPERATURE"][0]), RANGES["MODULE_TEMPERATURE"][1])
        a = min(max(round(a, 1), RANGES["AMBIENT_TEMPERATURE"][0]), RANGES["AMBIENT_TEMPERATURE"][1])
        return i, m, a

    midday = (hour >= 11) & (hour <= 13)
    q = np.quantile(irr[midday], 0.75) if midday.any() else 0.8
    afternoon = (hour >= 14) & (hour <= 16)
    q_cloud = np.quantile(irr[afternoon], 0.35) if afternoon.any() else 0.2

    return {
        "☀️ Clear midday": (*clip(pick(midday & (irr >= q), (0.9, 50.0, 32.0))), "12:00"),
        "⛅ Cloudy afternoon": (*clip(pick(afternoon & (irr <= q_cloud) & (irr > 0.03), (0.25, 35.0, 29.0))), "15:00"),
        "🌅 Early morning": (*clip(pick((hour >= 7) & (hour <= 8.5), (0.15, 28.0, 25.0))), "08:00"),
        "🌙 Night": (*clip(pick((hour >= 1) & (hour <= 3), (0.0, 22.0, 24.0))), "02:00"),
    }


PRESETS = make_presets()


def apply_preset(vals):
    irr, mod, amb, clock = vals
    st.session_state["irr"] = float(irr)
    st.session_state["mod"] = float(mod)
    st.session_state["amb"] = float(amb)
    st.session_state["clock"] = clock


# start the weather sliders on a sunny midday
_first = PRESETS["☀️ Clear midday"]
st.session_state.setdefault("irr", float(_first[0]))
st.session_state.setdefault("mod", float(_first[1]))
st.session_state.setdefault("amb", float(_first[2]))
st.session_state.setdefault("clock", _first[3])


@st.cache_data
def day_labels():
    # describes each day as sunny / mixed / cloudy, relative to the other days in the data
    h = np.asarray(df.index.hour)
    sub = df[(h >= 8) & (h <= 16)]
    daily = sub.groupby(sub.index.date)["IRRADIATION"].mean()
    lo, hi = daily.quantile([1 / 3, 2 / 3])
    out = {}
    for d, v in daily.items():
        out[d] = "☁️ cloudy" if v <= lo else ("⛅ mixed" if v <= hi else "☀️ sunny")
    return out


# ----------------------------------------------------------------------
# Header: what is this app for?
# ----------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
<h1>☀️ Solar Power Forecaster</h1>
<p>How much electricity will a solar power plant produce? This app learns from real data of a plant in India and
answers two questions: <b>"how much power does this weather give?"</b> and <b>"how much power will there be in one hour?"</b></p>
</div>
""",
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
c1.markdown(
    '<div class="card"><h4>🔆 1. Try the weather</h4><p>Move the sliders (sunlight, temperature, time of day) and see '
    "how much electricity the plant would produce.</p></div>",
    unsafe_allow_html=True,
)
c2.markdown(
    '<div class="card"><h4>⏱️ 2. Look one hour ahead</h4><p>Pick a past day and a time. The app only uses what was '
    "known at that moment and guesses the power one hour later.</p></div>",
    unsafe_allow_html=True,
)
c3.markdown(
    '<div class="card"><h4>📊 3. See how good it is</h4><p>Honest accuracy figures: when the forecast is useful, '
    "and when a simple guess is just as good.</p></div>",
    unsafe_allow_html=True,
)

with st.expander("Why does forecasting solar power matter?"):
    st.write(
        "Sunshine changes all day and from day to day, so a solar plant's output keeps changing. "
        "People who run the electricity grid need to know in advance how much power will arrive, so they can "
        "plan other sources and avoid shortages. Better forecasts mean less waste and a more reliable supply."
    )

st.write("")
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔆 Try the weather", "⏱️ Forecast the next hour", "📊 How good is it?", "ℹ️ About"]
)

# ======================================================================
# TAB 1: weather -> power
# ======================================================================
with tab1:
    st.subheader("What power does this weather give?")
    st.write(
        "Describe the weather with the sliders, or start from one of the quick examples. "
        "The model then tells you how much electricity the plant would be producing."
    )

    st.caption("Quick examples:")
    cols = st.columns(len(PRESETS))
    for i, (label, vals) in enumerate(PRESETS.items()):
        cols[i].button(label, on_click=apply_preset, args=(vals,), key=f"preset_{i}")

    left, right = st.columns(2)
    irr = left.slider(
        "☀️ Sunlight strength",
        RANGES["IRRADIATION"][0],
        RANGES["IRRADIATION"][1],
        step=0.01,
        key="irr",
        help="Measured by a sensor at the plant. 0 means no sun; around 1 means very strong sun.",
    )
    mod = left.slider(
        "🔲 Solar panel temperature (°C)",
        RANGES["MODULE_TEMPERATURE"][0],
        RANGES["MODULE_TEMPERATURE"][1],
        step=0.5,
        key="mod",
        help="Panels get much hotter than the air when the sun is strong.",
    )
    amb = right.slider(
        "🌡️ Air temperature (°C)",
        RANGES["AMBIENT_TEMPERATURE"][0],
        RANGES["AMBIENT_TEMPERATURE"][1],
        step=0.5,
        key="amb",
    )
    clock = right.select_slider("🕐 Time of day", options=CLOCKS, key="clock")

    hour = int(clock[:2]) + int(clock[3:]) / 60
    X = pd.DataFrame(
        [{"IRRADIATION": irr, "MODULE_TEMPERATURE": mod, "AMBIENT_TEMPERATURE": amb, "hour": hour}]
    )[v1["features"]]
    pred = max(float(v1["model"].predict(X)[0]), 0.0)
    pct = min(pred / PLANT_MAX * 100, 100.0)
    level, explanation = level_text(pct)

    with st.container(border=True):
        r1, r2 = st.columns([1, 1.4])
        with r1:
            st.caption("Predicted power output")
            st.markdown(f'<div class="big-number">{pred:,.0f}</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="pill">{level}</span>', unsafe_allow_html=True)
        with r2:
            st.progress(pct / 100, text=f"{pct:.0f}% of the highest output recorded at this plant")
            st.write(explanation)
            st.caption("Numbers are in the dataset's own power units: bigger means more electricity.")

    # how output changes with sunlight, keeping the other sliders fixed
    xs = np.linspace(RANGES["IRRADIATION"][0], RANGES["IRRADIATION"][1], 60)
    grid = pd.DataFrame(
        {"IRRADIATION": xs, "MODULE_TEMPERATURE": mod, "AMBIENT_TEMPERATURE": amb, "hour": hour}
    )[v1["features"]]
    curve = np.clip(v1["model"].predict(grid), 0, None)

    fig, ax = new_figure(10, 3.2)
    ax.plot(xs, curve, color=ORANGE, linewidth=2.5)
    ax.fill_between(xs, curve, color=ORANGE, alpha=0.12)
    ax.scatter([irr], [pred], color=BLUE, s=90, zorder=3, label="Your setting")
    ax.set_xlabel("Sunlight strength")
    ax.set_ylabel("Predicted power")
    ax.set_title("More sunshine means more power (other sliders kept as set)")
    legend(ax)
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "This tab estimates power from the weather **at the same moment**. It is not a forecast of the future; "
        "the next tab does that."
    )

# ======================================================================
# TAB 2: forecast one hour ahead
# ======================================================================
with tab2:
    st.subheader("What will the power be one hour from now?")
    st.write(
        "Imagine it is a certain time on a certain day. The model looks at what the plant has been doing "
        "(recent power, sunlight, temperatures, time of day) and **guesses the power one hour later**. "
        "Then you can compare the guess with what really happened."
    )
    st.info(
        "Heads-up: this replay uses past days that the model learned from, so it looks sharper than a real forecast "
        "would. See the **How good is it?** tab for the honest numbers."
    )

    labels = day_labels()
    days = sorted(set(df.index.date))
    default_day = next((d for d in days if labels.get(d) == "⛅ mixed"), days[len(days) // 2])

    day = st.selectbox(
        "Pick a day (labels compare it with the other days in the data)",
        days,
        index=days.index(default_day),
        format_func=lambda d: f"{d.strftime('%d %b %Y')}  ·  {labels.get(d, '')}",
    )
    day_df = df[df.index.date == day]
    times = list(day_df.index)
    start = min(times, key=lambda x: abs(x.hour + x.minute / 60 - 11))

    t = st.select_slider(
        "What time is it now? (slide to change)",
        options=times,
        value=start,
        format_func=lambda x: x.strftime("%H:%M"),
        key=f"time_{day}",
    )

    preds = np.clip(v2["model"].predict(day_df[v2["features"]]), 0, None)
    pos = times.index(t)
    now_power = float(day_df["AC_POWER"].iloc[pos])
    forecast = float(preds[pos])
    actual = float(day_df["target"].iloc[pos])
    t_target = t + pd.Timedelta(hours=1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Power now ({t:%H:%M})", f"{now_power:,.0f}", help="What the plant is producing at this moment.")
    m2.metric(f"Model's guess for {t_target:%H:%M}", f"{forecast:,.0f}", help="The forecast for one hour later.")
    m3.metric(f"What really happened at {t_target:%H:%M}", f"{actual:,.0f}")
    m4.metric("How far off", f"{abs(forecast - actual):,.0f}", help="Difference between the guess and reality.")

    miss_pct = abs(forecast - actual) / PLANT_MAX * 100
    direction = "too high" if forecast > actual else "too low"
    if now_power < 1 and actual < 1 and forecast < 1:
        st.info("🌙 There is no sunlight at this time: the plant produces nothing now or an hour later, "
                "so there is nothing to forecast. Slide to a daytime hour to see something interesting.")
    else:
        model_err = abs(forecast - actual)
        simple_err = abs(now_power - actual)
        closer = "closer than" if model_err < simple_err else "not closer than"
        msg = (
            f"The guess was **{direction} by {abs(forecast - actual):,.0f}**, which is "
            f"{pct_text(miss_pct)} of the plant's best output. It was **{closer}** the simple guess "
            f"'it will stay the same as now' (which would have been off by {simple_err:,.0f})."
        )
        if miss_pct < 3:
            st.success("🎯 Very close! " + msg)
        elif miss_pct < 8:
            st.success("👍 Good forecast. " + msg)
        elif miss_pct < 15:
            st.info("🙂 Fair forecast. " + msg)
        else:
            st.warning("⚠️ Big miss. A passing cloud or a sudden change is hard to see coming. " + msg)

    # chart: whole day
    x = day_df.index + pd.Timedelta(hours=1)
    fig, ax = new_figure(10, 3.8)
    ax.plot(x, day_df["target"].values, color=BLUE, linewidth=2.2, label="What really happened")
    ax.plot(x, preds, color=ORANGE, linewidth=2.2, label="Model's guess")
    ax.fill_between(x, day_df["target"].values, color=BLUE, alpha=0.10)
    ax.axvline(t_target, color=GREY, linestyle="--", linewidth=1)
    ax.scatter([t_target, t_target], [actual, forecast], color=[BLUE, ORANGE], s=70, zorder=3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    ax.set_xlabel("Time of day being forecast")
    ax.set_ylabel("Power output")
    ax.set_title(f"{day.strftime('%d %b %Y')}: guess vs reality (dashed line = the moment you picked)")
    legend(ax)
    st.pyplot(fig)
    plt.close(fig)

    daytime = ((day_df["target_hour"] >= 6) & (day_df["target_hour"] <= 18)).values
    if daytime.any():
        mae_day = float(np.mean(np.abs(day_df["target"].values[daytime] - preds[daytime])))
        st.caption(
            f"Average miss over this day's daylight hours: {mae_day:,.0f} "
            f"({pct_text(mae_day / PLANT_MAX * 100)} of the plant's best output)."
        )

# ======================================================================
# TAB 3: honest results
# ======================================================================
with tab3:
    horizon, means = load_results()

    st.subheader("How good are the forecasts, honestly?")
    st.write(
        "These figures come from the project's testing on days the model had **not** seen "
        "(four separate test periods of about a week each). "
        "'Average miss' is how far off the forecast is on average during daylight hours: **smaller is better**."
    )

    st.markdown("#### One hour ahead")
    k1, k2, k3 = st.columns(3)
    k1.metric(FRIENDLY["Persistence MAE"], f"{means['Persistence MAE']:,.0f}")
    k2.metric(FRIENDLY["Typical-day MAE"], f"{means['Typical-day MAE']:,.0f}")
    k3.metric(FRIENDLY["Random Forest MAE"], f"{means['Random Forest MAE']:,.0f}")

    better_simple = (means["Persistence MAE"] - means["Random Forest MAE"]) / means["Persistence MAE"] * 100
    better_typical = (means["Typical-day MAE"] - means["Random Forest MAE"]) / means["Typical-day MAE"] * 100
    st.success(
        f"For the next hour, the model misses by about **{better_simple:.0f}% less** than the simple guess "
        f"'same as now', and about **{better_typical:.0f}% less** than the typical-day average."
    )

    bar = means[RESULT_COLS].rename(index=FRIENDLY)
    fig, ax = new_figure(8, 3)
    bars = ax.bar(bar.index, bar.values, color=[GREY, BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, bar.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", color=GREY)
    ax.set_ylabel("Average miss (lower is better)")
    ax.set_title("One hour ahead, daylight hours")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### How far ahead is it useful?")
    fig, ax = new_figure(9, 3.6)
    pos_x = np.arange(len(horizon))
    ax.plot(pos_x, horizon["Persistence MAE"], marker="o", color=GREY, label=FRIENDLY["Persistence MAE"])
    ax.plot(pos_x, horizon["Typical-day MAE"], marker="o", color=BLUE, label=FRIENDLY["Typical-day MAE"])
    ax.plot(pos_x, horizon["Random Forest MAE"], marker="o", color=ORANGE, linewidth=2.5, label=FRIENDLY["Random Forest MAE"])
    ax.set_xticks(pos_x)
    ax.set_xticklabels(horizon.index)
    ax.set_xlabel("How far ahead we forecast")
    ax.set_ylabel("Average miss (lower is better)")
    legend(ax)
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "**What this means in plain words**\n"
        "- For roughly the **next hour**, the model clearly beats both simple alternatives, because the last "
        "few readings tell it about clouds that are nearby.\n"
        "- From about **three hours** ahead, a plain 'typical day' guess (the average for that time of day) does just as well. To forecast "
        "further, the model would need a real weather forecast as an input.\n"
        "- The 'same as now' guess gets worse and worse at 3 to 6 hours, because the sun keeps moving."
    )

# ======================================================================
# TAB 4: about
# ======================================================================
with tab4:
    st.subheader("About this project")
    st.write(
        "This is a BCA project. It uses real measurements from one solar power plant in India: how much "
        "electricity 22 inverters produced every 15 minutes, together with weather sensor readings, over "
        "34 days (mid-May to mid-June 2020)."
    )
    st.markdown(
        "**How the model works (in simple words)**\n\n"
        "The model is a *Random Forest*: a large group of simple decision trees that each learn rules such as "
        "'if the sun is strong and it is around noon, power is high'. When you ask a question, every tree "
        "gives an answer and the model averages them."
    )
    st.markdown(
        "**Words used in this app**\n"
        "- *Sunlight strength* (irradiation): how strong the sun is, as measured at the plant.\n"
        "- *Forecast*: a guess about the future. The first tab is an estimate for the present, not a forecast.\n"
        "- *Average miss*: the typical difference between a guess and what really happened.\n"
        "- *Simple guess ('same as now')*: assuming the next hour will look like the current one.\n"
        "- *Typical-day average*: the average power seen at each time of day across all days, ignoring today's conditions."
    )
    st.markdown(
        "**Limits to keep in mind**\n"
        "- Only 34 days from one plant, so it has not seen winter, monsoon or other locations.\n"
        "- It cannot see clouds before they arrive, which is why long-range forecasts need real weather forecasts.\n"
        "- The numbers are in the dataset's own power units and have not been converted."
    )
    st.caption("Data: Kaggle 'Solar Power Generation Data' (Plant 1). Built with Python, scikit-learn and Streamlit.")
