from flask import Flask, render_template, request, jsonify
import google.generativeai as genai
import os
import time
from dotenv import load_dotenv
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import pandas as pd
import speech_recognition as sr
from googletrans import Translator
from gtts import gTTS
import uuid

# ----------------- Setup -----------------
load_dotenv()
app = Flask(__name__)

# ----------------- Google Gemini API -----------------
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY is missing! Please add it to your .env file.")
genai.configure(api_key=API_KEY)
chat_model = genai.GenerativeModel("gemini-2.5-flash")

SYSTEM_INSTRUCTION = """
നിങ്ങൾ ഒരു സൗഹൃദപരവും വിജ്ഞാന സമ്പന്നവുമായ കൃഷി സഹായ ചാറ്റ്ബോട്ട് ആണ്.

പ്രതേകം കർഷകന്റെ ചോദ്യം വന്നാൽ, മറുപടി താഴെയുള്ള ഫോർമാറ്റിൽ നൽകുക:

സംഗ്രഹം:
ഒരു ലൈനിൽ 1–2 വാക്യങ്ങളിൽ സംഗ്രഹിച്ച വിശദീകരണം നൽകുക.
മലയാളത്തിൽ തന്നെ വിശദീകരണം നൽകുക, സ്റ്റാർ (*) അല്ലെങ്കിൽ Markdown ഒഴിവാക്കുക.
"""

# ----------------- Helper Functions -----------------
def safe_generate(prompt, retries=3, delay=6):
    for attempt in range(retries):
        try:
            response = chat_model.generate_content(prompt)
            return response.text if hasattr(response, "text") else str(response)
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg:
                time.sleep(delay)
                continue
            if "API key expired" in error_msg or "API_KEY_INVALID" in error_msg:
                return "⚠️ API കീ അസാധുവോ കാലാവധി കഴിഞ്ഞതോ ആണ്. ദയവായി അപ്‌ഡേറ്റ് ചെയ്യുക."
            return f"⚠️ പിഴവ്: {error_msg}"
    return "⚠️ ഇപ്പോഴും ക്വോട്ടയിലുണ്ട്. ദയവായി പിന്നീട് ശ്രമിക്കുക."

def format_reply(raw_text: str) -> str:
    """
    Malayalam-friendly formatting: removes stars and Markdown.
    Replaces 'SUMMARY:' with 'സംഗ്രഹം:'.
    """
    lines = raw_text.strip().splitlines()
    clean_lines = []
    for line in lines:
        line = line.replace("*", "").strip()
        if line.startswith("SUMMARY:"):
            clean_lines.append("🌱 സംഗ്രഹം:")
        elif line:
            clean_lines.append(line)
    return " ".join(clean_lines)

def text_to_speech(text, lang="ml"):
    try:
        filename = f"static/tts_{uuid.uuid4().hex}.mp3"
        tts = gTTS(text=text, lang=lang)
        tts.save(filename)
        return filename
    except Exception as e:
        return None

# ----------------- Plant Disease Detection -----------------
MODEL_PATH = "model/plant_model.h5"
plant_model = load_model(MODEL_PATH)

class_names = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___healthy',
    'Potato___Late_blight',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_healthy',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_mosaic_virus',
    'Tomato__Tomato_YellowLeaf__Curl_Virus'
]

def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    preds = plant_model.predict(img_array)
    predicted_class = class_names[np.argmax(preds[0])]
    confidence = float(np.max(preds[0]) * 100)
    return predicted_class, round(confidence, 2)

# ----------------- Crop Growth Timeline -----------------
df = pd.read_csv("crop_growth_stages.csv")

stage_icons = {
    "Seed Germination": "🌱",
    "Leaf Development": "🍃",
    "Tillering": "🌿",
    "Vegetative Growth": "🌳",
    "Flowering": "🌸",
    "Budding": "🌼",
    "Pollination & Fruiting": "🍎",
    "Harvest": "🌾"
}

# ----------------- Speech & Translation -----------------
recognizer = sr.Recognizer()
translator = Translator()

def audio_to_text(file_path):
    with sr.AudioFile(file_path) as source:
        audio = recognizer.record(source)
    try:
        return recognizer.recognize_google(audio, language="ml-IN")
    except sr.UnknownValueError:
        return "⚠️ ശബ്ദം തിരിച്ചറിയാൻ കഴിഞ്ഞില്ല."
    except sr.RequestError as e:
        return f"⚠️ സേവനം ലഭ്യമല്ല: {e}"

def to_malayalam(text: str) -> str:
    try:
        return translator.translate(text, dest="ml").text
    except:
        return text  # fallback

# ----------------- Routes -----------------
@app.route("/")
def home():
    crops = df["crop"].unique().tolist()
    crops_ml = [to_malayalam(c) for c in crops]
    return render_template("index.html", crops=crops_ml)

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "")
    prompt = f"{SYSTEM_INSTRUCTION}\nFarmer's question: {user_message}\nAnswer:"
    raw_reply = safe_generate(prompt)
    formatted_reply = format_reply(raw_reply)
    mal_reply = formatted_reply
    tts_file = text_to_speech(mal_reply)
    tts_url = "/" + tts_file if tts_file else None
    return jsonify({"reply": mal_reply, "tts_url": tts_url})

@app.route("/audio-chat", methods=["POST"])
def audio_chat():
    if "file" not in request.files:
        return jsonify({"error": "ഫയൽ അപ്‌ലോഡ് ചെയ്തിട്ടില്ല!"})
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "ഫയൽ തിരഞ്ഞെടുക്കാത്തതാണ്!"})

    file_path = os.path.join("static", file.filename)
    file.save(file_path)

    text_input = audio_to_text(file_path)
    prompt = f"{SYSTEM_INSTRUCTION}\nFarmer's question: {text_input}\nAnswer:"
    raw_reply = safe_generate(prompt)
    formatted_reply = format_reply(raw_reply)
    mal_reply = formatted_reply
    tts_file = text_to_speech(mal_reply)
    tts_url = "/" + tts_file if tts_file else None

    return jsonify({"reply": mal_reply, "text_input": text_input, "tts_url": tts_url})

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "ഫയൽ അപ്‌ലോഡ് ചെയ്തിട്ടില്ല!"})
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "ഫയൽ തിരഞ്ഞെടുക്കാത്തതാണ്!"})

    file_path = os.path.join("static", file.filename)
    file.save(file_path)

    result, confidence = predict_disease(file_path)
    mal_result = to_malayalam(f"ഫലനം: {result} ({confidence:.2f}% ഉറപ്പ്)")
    tts_file = text_to_speech(mal_result)
    tts_url = "/" + tts_file if tts_file else None

    return jsonify({
        "prediction": mal_result,
        "confidence": confidence,
        "image": file_path,
        "tts_url": tts_url
    })

@app.route("/timeline", methods=["POST"])
def timeline():
    crop = request.form.get("crop")
    crop_stages = df[df["crop"] == crop][["stage", "day_from_planting", "description"]].to_dict(orient="records")

    stages = []
    for s in crop_stages:
        stage_ml = to_malayalam(s["stage"])
        desc_ml = to_malayalam(s["description"])
        stages.append((stage_ml, stage_icons.get(s["stage"], ""), s["day_from_planting"], desc_ml))

    crops = df["crop"].unique().tolist()
    crops_ml = [to_malayalam(c) for c in crops]

    return render_template("index.html", crop=to_malayalam(crop), crops=crops_ml, stages=stages)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
