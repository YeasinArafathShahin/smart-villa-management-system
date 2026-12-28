# Cell 1: Built-in Smart Villa NLP dataset
import json
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

dataset = [
    # going_home
    ("i am going home", "going_home"),
    ("heading home now", "going_home"),
    ("im on my way home", "going_home"),
    ("prepare the house for me", "going_home"),
    ("make my home comfortable before i arrive", "going_home"),
    ("coming back in 15 minutes", "going_home"),
    ("get the villa ready", "going_home"),
    # good_night
    ("good night", "good_night"),
    ("going to sleep now", "good_night"),
    ("bedtime mode", "good_night"),
    ("shut down the house for night", "good_night"),
    ("lock everything and sleep", "good_night"),
    # control_ac
    ("turn on the ac in living room", "control_ac"),
    ("cool the bedroom to 21", "control_ac"),
    ("turn off gym ac", "control_ac"),
    ("set living room temperature to 22", "control_ac"),
    ("switch off bedroom cooling", "control_ac"),
    ("make the kitchen cooler", "control_ac"),
    # control_light
    ("turn off lights in kitchen", "control_light"),
    ("switch on living room lights", "control_light"),
    ("turn off bedroom lamp", "control_light"),
    ("lights on in the gym", "control_light"),
    ("turn off garage light", "control_light"),
    ("dim garden lights", "control_light"),
    # gate_security
    ("lock the gate", "gate_security"),
    ("unlock the front gate", "gate_security"),
    ("block the door", "gate_security"),
    ("open the garage door", "gate_security"),
    ("close the garage", "gate_security"),
    ("is the gate locked", "gate_security"),
    # open_camera
    ("show me the front gate camera", "open_camera"),
    ("open kitchen cam", "open_camera"),
    ("view garage camera", "open_camera"),
    ("watch gym cctv", "open_camera"),
    ("check garden camera feed", "open_camera"),
    # air_quality
    ("how is the air quality", "air_quality"),
    ("check co2 level", "air_quality"),
    ("is the air fresh", "air_quality"),
    ("open window for fresh air", "air_quality"),
    ("close the window", "air_quality"),
    ("check outdoor aqi", "air_quality"),
    # power_water
    ("how much power is the house using", "power_water"),
    ("check electricity load", "power_water"),
    ("what is the water tank level", "power_water"),
    ("start garden irrigation", "power_water"),
    ("stop watering the garden", "power_water"),
    ("check soil moisture", "power_water"),
    # status_summary
    ("give me a house summary", "status_summary"),
    ("what is the villa status", "status_summary"),
    ("how is everything at home", "status_summary"),
    ("status report", "status_summary"),
]

# Save dataset to JSON for your GitHub repo
with open("/kaggle/working/training_data.json", "w") as f:
    json.dump([{"text": t, "intent": i} for t, i in dataset], f, indent=2)

# Cell 2: Train NLP pipeline
texts = [t for t, _ in dataset]
labels = [l for _, l in dataset]

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42, stratify=labels
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
    ("clf", LogisticRegression(max_iter=1000, C=5.0)),
])
model.fit(X_train, y_train)

preds = model.predict(X_test)
print(classification_report(y_test, preds, zero_division=0))

# Retrain on 100% of data and export
model.fit(texts, labels)
joblib.dump(model, "/kaggle/working/villa_nlp_model.joblib")
print("Saved villa_nlp_model.joblib")

# Cell 3: Full inference with entity extraction (room + temp + action)
ROOMS = ["living room", "bedroom", "kitchen", "gym", "garage", "garden"]

def parse_command(text):
    q = text.lower()
    probs = model.predict_proba([q])[0]
    idx = probs.argmax()
    intent = model.classes_[idx]
    confidence = round(float(probs[idx]), 3)
    room = next((r for r in ROOMS if r in q), None)
    temp_match = re.search(r"\b(1[6-9]|2[0-9]|30)\b", q)
    temp = int(temp_match.group(1)) if temp_match else None
    action = "off" if any(w in q for w in ["off", "close", "lock", "stop", "block"]) else (
        "on" if any(w in q for w in ["on", "open", "unlock", "start", "cool"]) else None
    )
    return {"intent": intent, "confidence": confidence, "room": room, "action": action, "temp": temp}

# Quick test
for sample in [
    "hey i am heading home soon",
    "cool the bedroom down to 20",
    "shut off the kitchen lights",
    "check if the garage cam is okay",
    "how much electricity am i burning",
]:
    print(sample, "->", parse_command(sample))
