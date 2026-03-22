import streamlit as st
import pandas as pd

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Agri AI Dashboard", layout="wide")

# ---------------- LOAD ----------------
df = pd.read_csv("FINAL_READY_DATASET.csv")
df.columns = df.columns.str.strip().str.replace(" ", "_")

# ---------------- HEADER ----------------
st.title("🌾 Smart Crop Recommendation System")

# ---------------- INPUT ----------------
c1, c2, c3 = st.columns(3)

with c1:
    district = st.selectbox("📍 Select District", sorted(df["District"].unique()))

with c2:
    season = st.selectbox("🌦 Select Season", ["Kharif", "Rabi"])

with c3:
    crop_input = st.selectbox("🌱 Risk Check Crop", ["None"] + sorted(df["Crop"].unique()))

# ---------------- FILTER (SEASON FIXED) ----------------
df_d = df[
    (df["District"] == district) &
    ((df["Season"] == season) | (df["Season"] == "Annual"))
].copy()

# ---------------- FINAL SCORE ----------------
df_d["Final_Score"] = (
    0.6 * df_d["Suitability_Score"] +
    0.4 * df_d["ML_Prediction"]
)

df_sorted = df_d.sort_values(by="Final_Score", ascending=False)

# =========================
# ✅ BEST CROPS (REAL LOGIC)
# =========================
top = df_sorted[df_sorted["Final_Score"] > 0.55]

# fallback if nothing passes threshold
if top.empty:
    top = df_sorted.head(2)

top = top.head(3)

# =========================
# ✅ AVOID CROPS (REAL LOGIC)
# =========================
avoid = df_sorted[df_sorted["Final_Score"] < 0.45]

# remove overlap
avoid = avoid[~avoid["Crop"].isin(top["Crop"])]

avoid = avoid.head(3)

# =========================
# ✅ ALTERNATE CROPS
# =========================
existing_crops = set(df_d["Crop"])

alternate = df[
    (~df["Crop"].isin(existing_crops)) &
    (df["Suitability_Score"] > 0.6)
].drop_duplicates(subset=["Crop"]).head(5)

# ---------------- LABEL FUNCTION ----------------
def match_label(score):
    if score >= 0.7:
        return "✅ Good"
    elif score >= 0.4:
        return "🟡 Moderate"
    else:
        return "❌ Poor"

# ---------------- LAYOUT ----------------
left, right = st.columns([2, 1])

# ================= LEFT =================
with left:

    count = len(top)
    st.subheader(f"🌿 Best Suitable Crops ({count})")

    if top.empty:
        st.warning("⚠️ No suitable crops found for this season.")
    else:
        for _, row in top.iterrows():
            st.markdown(f"""
            ### 🌱 {row['Crop'].title()}
            - ⭐ Score: {round(row['Final_Score'], 2)}
            - 💧 Water: {match_label(row['Water_Score'])}
            - 🌡 Temp: {match_label(row['Temp_Score'])}
            - 🌱 Soil: {match_label(row['Soil_Score'])}
            """)

    st.subheader("🔄 Alternate Crops")

    if alternate.empty:
        st.info("No alternate crops available")
    else:
        for _, row in alternate.iterrows():
            st.markdown(f"""
            - 🌿 {row['Crop'].title()} (Suitability: {round(row['Suitability_Score'], 2)})
            """)

# ================= RIGHT =================
with right:

    st.subheader("🚫 Crops to Avoid")

    if avoid.empty:
        st.info("✅ No major risk crops for this season.")
    else:
        for _, row in avoid.iterrows():
            st.markdown(f"- 🚫 {row['Crop'].title()}")

    st.subheader("⚠️ Risk Prediction")

    if crop_input != "None":

        row = df[
            (df["District"] == district) &
            (df["Crop"] == crop_input)
        ]

        if not row.empty:

            score = row.iloc[0]["Final_Score"]

            if score >= 0.7:
                st.success("🟢 Safe to Grow")
            elif score >= 0.5:
                st.warning("🟡 Moderate Risk")
            else:
                st.error("🔴 High Risk")

            st.progress(float(score))

            st.markdown("### 🔍 Why?")
            st.write({
                "Water": match_label(row.iloc[0]["Water_Score"]),
                "Temp": match_label(row.iloc[0]["Temp_Score"]),
                "Soil": match_label(row.iloc[0]["Soil_Score"]),
            })