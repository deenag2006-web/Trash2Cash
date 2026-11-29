import streamlit as st
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from gtts import gTTS
from datetime import date
import io

st.set_page_config(page_title="Trash2Cash", page_icon="♻️", layout="centered")

st.markdown("""
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 100%);
        color: white;
        padding: 20px;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 14px;
    }
    .value-card {
        background-color: #e8f5e9;
        padding: 16px;
        border-radius: 12px;
        border-left: 6px solid #2e7d32;
        margin: 12px 0;
    }
    .basket-card {
        background-color: #fffde7;
        padding: 16px;
        border-radius: 12px;
        border-left: 6px solid #fbc02d;
        margin: 12px 0;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

if "basket" not in st.session_state:
    st.session_state.basket = []

st.markdown("""
<div class="hero-banner">
    <h1 style="margin:0; font-size:2rem;">♻️ Trash2Cash</h1>
    <p style="margin:6px 0 0 0; font-size:0.95rem; opacity:0.95;">
        Smart AI Scrap Identification & Price Awareness Assistant
    </p>
</div>
""", unsafe_allow_html=True)

st.info(
    "⚠️ **Indicative Estimate Only:** Prices shown are reference estimates from dated local sources "
    "and do not guarantee actual buyer payouts."
)

CSV_FILE = "Scrap_prices.csv"

def load_prices():
    return pd.read_csv(CSV_FILE)

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

df = load_prices()
model = load_model()

with st.sidebar:
    st.header("📋 Reference Rate Card")
    st.caption("Transparent, source-dated local estimates:")
    st.dataframe(
        df[["Material", "Price_Per_Kg_INR", "Location", "Date_Collected"]],
        hide_index=True,
        use_container_width=True
    )
    st.markdown("---")
    st.caption("👩‍💻 **Gorra Deena** | MBA-I Year, Pendekanti Institute of Management")

main_tab, admin_tab = st.tabs(["♻️ Scrap Price Assistant", "📅 Update Daily Prices"])

with main_tab:
    LABEL_MAP = {
        "bottle": "Plastic (PET Bottles)",
        "cup": "Plastic (PET Bottles)",
        "vase": "Plastic (PET Bottles)",
        "wine glass": "Plastic (PET Bottles)",
        "book": "Newspaper",
        "suitcase": "Cardboard",
        "backpack": "Cardboard",
        "cell phone": "Electronic Waste (E-Waste)",
        "laptop": "Electronic Waste (E-Waste)",
        "keyboard": "Electronic Waste (E-Waste)",
        "mouse": "Electronic Waste (E-Waste)",
        "tv": "Electronic Waste (E-Waste)",
        "remote": "Electronic Waste (E-Waste)",
    }

    st.subheader("Step 1️⃣: Scan or Upload Scrap Item")
    tab_cam, tab_upload = st.tabs(["📸 Take Live Photo", "📁 Upload Photo"])

    image_file = None
    with tab_cam:
        cam_photo = st.camera_input("Point camera at the scrap item and click 'Take Photo'")
        if cam_photo:
            image_file = cam_photo

    with tab_upload:
        uploaded_photo = st.file_uploader(
            "Upload a clear saved photo (JPG / PNG)",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_photo:
            image_file = uploaded_photo

    suggested_category = df["Material"].tolist()

    if image_file is not None:
        img = Image.open(image_file)
        st.image(img, caption="Selected Scrap Item", use_container_width=True)

        with st.spinner("🔍 AI is identifying the material..."):
            results = model(img, conf=0.15)
            detected_names = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls)
                    detected_names.append(model.names[cls_id])

        if detected_names:
            mapped = None
            top_object = detected_names
            for obj in detected_names:
                if obj in LABEL_MAP:
                    top_object = obj
                    mapped = LABEL_MAP[obj]
                    break

            if mapped and mapped in df["Material"].values:
                suggested_category = mapped
                st.success(f"🤖 **AI Detected:** `{top_object}` → Suggested: **{suggested_category}**")
            else:
                st.warning(f"🤖 **AI Detected:** `{top_object}` (Please confirm the exact category below)")
        else:
            st.warning("🤖 **AI could not clearly identify the item.** Please select the material manually below.")

            st.subheader("Step 2️⃣: Confirm Material & Weight")
    col1, col2 = st.columns(2)

    materials_list = df["Material"].tolist()
    default_index = materials_list.index(suggested_category) if suggested_category in materials_list else 0

    with col1:
        selected_material = st.selectbox("Verify or select material:", materials_list, index=default_index)

    with col2:
        weight = st.number_input("Weight (kg):", min_value=0.1, max_value=1000.0, value=1.0, step=0.5)

    row = df[df["Material"] == selected_material].head(1)
    rate = float(row["Price_Per_Kg_INR"].squeeze())
    city = str(row["Location"].squeeze())
    source = str(row["Source"].squeeze())
    date_collected = str(row["Date_Collected"].squeeze())
    estimated_value = weight * rate

    st.caption(f"📌 Reference Rate: **₹{rate:.0f}/kg** | {city} | Source: {source} ({date_collected})")

    st.markdown(f"""
    <div class="value-card">
        <h3 style="margin:0; color:#1b5e20;">💰 Item Indicative Value: ₹{estimated_value:,.2f}</h3>
        <p style="margin:4px 0 0 0; font-size:14px;">{selected_material} ({weight} kg × ₹{rate:.0f}/kg)</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("➕ Add Item to Multi-Item Scrap Basket"):
        st.session_state.basket.append({
            "Material": selected_material,
            "Weight (kg)": weight,
            "Rate (₹/kg)": rate,
            "Indicative Value (₹)": round(estimated_value, 2)
        })
        st.toast(f"Added {weight} kg of {selected_material}!", icon="✅")

    if len(st.session_state.basket) > 0:
        st.subheader("🧺 Multi-Item Scrap Basket")
        basket_df = pd.DataFrame(st.session_state.basket)
        st.dataframe(basket_df, hide_index=True, use_container_width=True)

        active_total = basket_df["Indicative Value (₹)"].sum()
        total_weight = basket_df["Weight (kg)"].sum()

        st.markdown(f"""
        <div class="basket-card">
            <h3 style="margin:0; color:#f57f17;">🧾 Combined Basket Estimate: ₹{active_total:,.2f}</h3>
            <p style="margin:4px 0 0 0; font-size:14px;">Total Weight: {total_weight:.1f} kg across {len(basket_df)} item(s)</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🗑️ Clear Scrap Basket"):
            st.session_state.basket = []
            st.rerun()
    else:
        active_total = estimated_value

    st.subheader("Step 3️⃣: Compare Buyer's Offer")
    buyer_offer = st.number_input("Enter buyer's offered amount (₹):", min_value=0.0, value=0.0, step=10.0)

    if buyer_offer > 0:
        diff = buyer_offer - active_total
        if diff >= 0:
            st.success(f"✅ **Good Offer!** Buyer is offering **₹{diff:,.2f} MORE** than the indicative estimate (₹{active_total:,.2f}).")
        else:
            st.error(f"⚠️ **Below Estimate:** Buyer's offer is **₹{abs(diff):,.2f} LESS** than the indicative estimate (₹{active_total:,.2f}).")

    st.subheader("Step 4️⃣: Listen in Your Language")
    lang_choice = st.radio("Select Voice Language:", ["English", "Hindi", "Telugu"], horizontal=True)

    if st.button("🔊 Read Estimate Aloud"):
        if len(st.session_state.basket) > 0:
            items_en = ", ".join([f"{item['Weight (kg)']} kg of {item['Material']}" for item in st.session_state.basket])
            items_hi = ", ".join([f"{item['Weight (kg)']} kilo {item['Material']}" for item in st.session_state.basket])
            items_te = ", ".join([f"{item['Weight (kg)']} kilola {item['Material']}" for item in st.session_state.basket])

            if lang_choice == "English":
                speech_text = f"Your scrap basket includes {items_en}. The combined indicative estimated value is {active_total:.0f} rupees."
                lang_code = "en"
            elif lang_choice == "Hindi":
                speech_text = f"Aapki tokri mein {items_hi} hain. Kul anumanit keemat {active_total:.0f} rupaye hai."
                lang_code = "hi"
            else:
                speech_text = f"Mee basket lo {items_te} unnayi. Mottham anchana viluva {active_total:.0f} rupayalu."
                lang_code = "te"
        else:
            if lang_choice == "English":
                speech_text = f"Selected material is {selected_material}. For {weight} kilograms, the indicative estimated value is {active_total:.0f} rupees."
                lang_code = "en"
            elif lang_choice == "Hindi":
                speech_text = f"Chuna gaya samaan {selected_material} hai. {weight} kilo ke liye anumanit keemat {active_total:.0f} rupaye hai."
                lang_code = "hi"
            else:
                speech_text = f"Enchukonna vasthuvu {selected_material}. {weight} kilolaku anchana viluva {active_total:.0f} rupayalu."
                lang_code = "te"

        try:
            tts = gTTS(text=speech_text, lang=lang_code)
            audio_fp = io.BytesIO()
            tts.write_to_fp(audio_fp)
            audio_fp.seek(0)
            st.audio(audio_fp, format="audio/mp3")
        except Exception:
            st.warning("Voice output requires an active internet connection.")

with admin_tab:
    st.subheader("📅 Daily Scrap Rate Manager")
    st.write("Update today's local reference prices or add a new recyclable category without editing code.")

    st.dataframe(df, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.markdown("### ✏️ Update Existing Material Rate")
    edit_mat = st.selectbox("Select material to update:", df["Material"].tolist(), key="edit_mat")
    current_rate = float(df[df["Material"] == edit_mat]["Price_Per_Kg_INR"].head(1).squeeze())
    new_rate = st.number_input("New Indicative Price (₹/kg):", min_value=1.0, value=current_rate, step=1.0)
    new_source = st.text_input("Source / Market Reference:", value="Daily Local Market Check")

    if st.button("💾 Save Updated Daily Price"):
        df.loc[df["Material"] == edit_mat, "Price_Per_Kg_INR"] = new_rate
        df.loc[df["Material"] == edit_mat, "Source"] = new_source
        df.loc[df["Material"] == edit_mat, "Date_Collected"] = str(date.today())
        df.to_csv(CSV_FILE, index=False)
        st.success(f"✅ Updated **{edit_mat}** to **₹{new_rate:.0f}/kg** for **{date.today()}**!")
        st.rerun()

    st.markdown("---")
    st.markdown("### ➕ Add New Material Category")
    new_cat_name = st.text_input("New Material Name (e.g., Brass / Glass Bottles):")
    new_cat_price = st.number_input("Indicative Price (₹/kg):", min_value=1.0, value=20.0, step=1.0, key="new_cat_price")
    new_cat_city = st.text_input("City / Location:", value="Hyderabad")

    if st.button("➕ Add Material to Price List"):
        if new_cat_name.strip():
            new_row = pd.DataFrame([{
                "Material": new_cat_name.strip(),
                "Price_Per_Kg_INR": new_cat_price,
                "Location": new_cat_city.strip(),
                "Source": "Local Scrap Reference",
                "Date_Collected": str(date.today())
            }])
            df = pd.concat([df, new_row], ignore_index=True)
            df.to_csv(CSV_FILE, index=False)
            st.success(f"✅ Added **{new_cat_name}** at **₹{new_cat_price:.0f}/kg**!")
            st.rerun()
        else:
            st.warning("Please enter a material name first.")
