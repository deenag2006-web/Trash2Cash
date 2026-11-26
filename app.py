import streamlit as st
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from gtts import gTTS
import io

st.title("Trash2Cash - AI Scrap Identification & Price Assistant")
st.caption("Disclaimer: Prices shown are indicative estimates only and depend on city, quality, and buyer.")

# Load price list
df = pd.read_csv("Scrap_prices.csv")
materials_list = df["Material"].tolist()

# Load lightweight YOLO model
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# Step 1: Photo upload & AI suggestion
uploaded_file = st.file_uploader("Step 1: Upload a photo of your recyclable item", type=["jpg", "jpeg", "png"])
suggested_index = 0

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Item", width=250)
    
    with st.spinner("AI is analyzing the image..."):
        results = model(image)
        detected_labels = [model.names[int(box.cls)] for r in results for box in r.boxes]
        
    if detected_labels:
        top_object = detected_labels[0]
        st.write(f"**AI Detected Object:** {top_object}")
        if "bottle" in top_object or "cup" in top_object:
            suggested_index = materials_list.index("Plastic (PET Bottles)")
        elif "book" in top_object:
            suggested_index = materials_list.index("Newspaper")
        st.info(f"AI Suggested Category: **{materials_list[suggested_index]}** (Please verify below)")
    else:
        st.warning("AI could not clearly identify the item. Please select the material manually below.")

# Step 2: User confirmation or correction
material = st.selectbox("Step 2: Confirm or correct material category:", materials_list, index=suggested_index)

# Show indicative price details
row = df[df["Material"] == material].iloc[0]
price_per_kg = row["Price_Per_Kg_INR"]
st.info(f"Indicative Price: ₹{price_per_kg}/kg | Location: {row['Location']} | Source: {row['Source']} | Date: {row['Date_Collected']}")

# Step 3: Weight entry & calculation
weight = st.number_input("Step 3: Enter weight in kilograms (kg):", min_value=0.0, step=0.5)
estimated_value = weight * price_per_kg
st.subheader(f"Estimated Value: ₹{estimated_value:.2f}")

# Step 4: Buyer offer comparison
buyer_offer = st.number_input("Step 4: Enter buyer's offer (₹) to compare (optional):", min_value=0.0, step=1.0)
comparison_text = ""
if buyer_offer > 0:
    diff = buyer_offer - estimated_value
    if diff >= 0:
        comparison_text = f"The buyer's offer is {diff:.0f} rupees higher than or equal to the indicative estimate."
        st.success(comparison_text)
    else:
        comparison_text = f"The buyer's offer is {abs(diff):.0f} rupees lower than the indicative estimate."
        st.warning(comparison_text)

# Step 5: Voice output (English, Hindi, Telugu)
st.divider()
lang_choice = st.selectbox("Step 5: Select language to listen to the result:", ["English", "Hindi", "Telugu"])
if st.button("Read Result Aloud"):
    if lang_choice == "Hindi":
        speech_text = f"चुनी गई सामग्री {material} है। {weight} किलोग्राम का अनुमानित मूल्य {estimated_value:.0f} रुपये है।"
        lang_code = "hi"
    elif lang_choice == "Telugu":
        speech_text = f"ఎంచుకున్న పదార్థం {material}. {weight} కిలోల అంచనా విలువ {estimated_value:.0f} రూపాయలు."
        lang_code = "te"
    else:
        speech_text = f"Selected material is {material}. For {weight} kilograms, the indicative estimated value is {estimated_value:.0f} rupees. {comparison_text}"
        lang_code = "en"
        
    tts = gTTS(text=speech_text, lang=lang_code)
    audio_bytes = io.BytesIO()
    tts.write_to_fp(audio_bytes)
    st.audio(audio_bytes.getvalue(), format="audio/mp3")