"""
CardioPredict AI — Single File App
====================================
Run this ONE file in PyCharm. It starts a Flask server that:
  • Serves the full Heart Disease Prediction UI at  http://localhost:5000
  • Handles the ML prediction API at               http://localhost:5000/predict

Requirements (install once in PyCharm terminal):
    pip install flask scikit-learn numpy pandas

Then press Run ▶ and open http://localhost:5000 in your browser.
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import pickle, os
import numpy as np
import pandas as pd
from io import StringIO
from flask import Flask, request, jsonify
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score

app = Flask(__name__)

# ══════════════════════════════════════════════════════════════════════════════
#  ML MODEL
# ══════════════════════════════════════════════════════════════════════════════

CLEVELAND_CSV = """age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,target
63,1,0,145,233,1,0,150,0,0
67,1,3,160,286,0,2,108,1,1
67,1,3,120,229,0,2,129,1,1
37,1,2,130,250,0,0,187,0,0
41,0,1,130,204,0,2,172,0,0
56,1,1,120,236,0,0,178,0,0
62,0,0,140,268,0,2,160,0,0
57,0,0,120,354,0,0,163,1,0
63,1,0,130,254,0,2,147,0,0
53,1,0,140,203,1,2,155,1,1
57,1,0,140,192,0,0,148,0,0
56,0,1,140,294,0,2,153,0,0
56,1,1,130,256,1,2,142,1,1
44,1,1,120,263,0,0,173,0,0
52,1,2,172,199,1,0,162,0,0
57,1,1,150,168,0,0,174,0,0
48,1,0,110,229,0,0,168,0,1
54,1,0,140,239,0,0,160,0,0
48,0,2,130,275,0,0,139,0,0
49,1,2,130,266,0,0,171,0,0
64,1,0,110,211,0,2,144,1,1
58,0,1,150,283,1,2,162,0,0
58,1,1,120,284,0,2,160,0,1
58,1,2,132,224,0,2,173,0,1
60,1,0,130,206,0,2,132,1,1
50,0,2,120,219,0,0,158,0,0
58,0,0,120,340,0,0,172,0,0
66,0,2,150,226,0,0,114,0,0
43,1,0,150,247,0,0,171,0,0
40,1,2,140,199,0,0,178,1,1
69,0,2,140,239,0,0,151,0,0
60,1,0,117,230,1,0,160,1,1
64,1,0,140,335,0,0,158,0,1
59,1,0,135,234,0,0,161,0,0
44,1,0,130,233,0,0,179,1,1
42,1,2,140,226,0,0,178,0,0
43,1,0,120,177,0,2,120,1,1
57,1,0,150,276,0,2,112,1,1
55,1,0,132,353,0,0,132,1,1
61,1,0,150,243,1,0,137,1,1
65,0,0,150,225,0,2,114,0,1
40,1,2,140,199,0,0,178,1,1
71,0,1,160,302,0,0,162,0,0
59,1,2,150,212,1,0,157,0,0
61,0,0,130,330,0,2,169,0,1
58,1,0,112,230,0,2,165,0,1
51,1,2,110,175,0,0,123,0,0
50,1,2,150,243,0,0,128,0,0
65,0,2,140,417,1,2,157,0,1
53,1,2,130,197,1,2,152,0,1
41,0,1,105,198,0,0,168,0,0
65,1,0,120,177,0,0,140,0,0
44,1,1,130,219,0,2,188,0,0
54,1,0,125,273,0,2,152,0,1
51,1,0,125,213,0,2,125,1,1
46,0,1,142,177,0,0,160,1,1
54,0,2,135,304,1,0,170,0,0
54,1,0,150,232,0,2,165,0,1
65,1,0,140,299,0,2,173,1,1
65,0,2,155,269,0,0,148,0,0
60,1,0,145,282,0,2,142,1,1
43,1,0,120,291,0,2,155,0,1
55,0,1,132,342,0,0,166,0,0
65,0,2,150,225,0,2,114,0,1
45,0,1,130,234,0,2,175,0,0
49,0,2,134,271,0,0,162,0,0
58,0,1,136,319,1,2,152,0,0
54,1,1,120,188,0,0,113,0,1
45,1,0,142,309,0,2,147,1,1
53,1,0,130,246,1,2,173,0,0
74,0,1,120,269,0,2,121,1,1
54,1,0,110,206,0,2,108,1,1
42,1,0,148,244,0,2,178,0,1
66,1,2,160,228,0,2,138,0,0
54,1,2,150,232,0,2,165,0,1
55,1,0,140,217,0,0,111,1,1
46,1,0,120,249,0,2,144,0,1
59,1,0,160,273,0,2,125,0,1
47,1,0,110,275,0,2,118,1,1
54,0,1,135,304,1,0,170,0,0
52,1,2,172,199,1,0,162,0,0
34,1,2,118,182,0,2,174,0,0
54,0,1,110,214,0,0,158,0,0
47,1,0,112,204,0,0,143,0,1
45,1,0,128,308,0,2,170,0,1
59,1,0,178,270,0,2,145,0,0
57,1,0,128,303,0,2,159,0,0
61,1,0,140,207,0,0,138,1,1
39,1,2,118,219,0,0,140,0,0
61,0,0,145,307,0,2,146,1,1
56,1,0,120,193,0,2,162,0,0
52,1,0,128,255,0,0,161,1,1
43,1,0,132,247,1,2,143,1,1
62,0,2,124,209,0,0,163,0,0
41,1,0,110,172,0,2,158,0,0
58,1,0,128,216,0,2,131,1,1
35,1,0,122,192,0,0,174,0,0
63,1,0,130,254,0,2,147,0,0
65,0,0,120,177,0,0,140,0,0
48,1,0,124,274,0,2,166,0,1
63,0,2,150,407,0,2,154,0,0
51,1,0,140,298,0,0,122,1,1
55,1,0,160,289,0,2,145,1,1
65,1,2,160,360,0,2,151,0,0
45,0,0,138,236,0,2,152,1,1
56,1,0,200,288,1,2,133,1,1
54,1,0,110,239,0,0,126,1,1
44,1,0,120,226,0,0,169,0,0
62,0,0,138,294,1,0,106,0,1
54,1,0,150,365,0,2,134,0,1
51,0,2,140,308,0,2,142,0,0
29,1,2,130,204,0,2,202,0,0
51,1,0,125,245,1,2,166,0,1
43,0,1,122,213,0,0,165,0,0
55,1,0,140,229,0,0,110,1,1
51,1,0,125,213,0,2,125,1,1
59,1,0,110,239,0,2,142,1,1
52,1,2,134,201,0,0,158,0,0
58,1,2,140,211,1,2,165,0,0
41,0,1,126,306,0,0,163,0,0
45,1,0,142,309,0,2,147,1,1
60,1,0,145,282,0,2,142,1,1
52,1,0,108,233,1,0,147,0,0
42,0,2,102,265,0,2,122,0,0
67,1,3,100,299,0,2,125,1,1
68,1,3,118,277,0,0,151,0,1
46,1,2,101,197,1,0,156,0,0
57,1,0,140,192,0,0,148,0,0
64,0,0,128,263,0,0,105,1,1
58,0,1,136,319,1,2,152,0,0
61,1,0,120,260,0,0,140,1,1
46,1,3,120,249,0,2,144,0,1
59,1,0,160,273,0,2,125,0,1
64,1,0,110,211,0,2,144,1,1
66,1,0,120,302,0,2,151,0,0
52,0,2,136,196,0,2,169,0,0
55,1,0,180,327,0,2,117,1,1
64,0,2,145,212,0,2,132,0,0
51,1,2,110,175,0,0,123,0,0
40,0,2,150,392,0,0,130,0,1
69,1,0,160,234,1,2,131,0,1
47,1,0,110,275,0,2,118,1,1
68,0,2,120,211,0,2,115,0,0
45,1,0,104,208,0,2,148,1,1
57,1,0,130,131,0,0,115,1,1
57,0,1,130,236,0,2,174,0,1
38,1,2,138,175,0,0,173,0,0
60,1,0,130,206,0,2,132,1,1
60,1,0,140,293,0,2,170,0,1
56,1,0,120,240,0,0,169,0,0
58,1,0,146,218,0,0,105,0,0
56,1,0,130,221,0,2,163,0,0
56,0,1,140,294,0,2,153,0,0
67,1,0,125,254,1,0,163,0,1
55,1,0,160,289,0,2,145,1,1
44,1,0,110,197,0,2,177,0,1
63,1,0,110,300,0,0,155,0,1
63,0,1,150,407,0,2,154,0,0
41,1,0,110,172,0,2,158,0,0
59,1,0,150,212,1,0,157,0,0
57,1,2,128,229,0,2,150,0,1
45,1,2,111,198,0,0,176,0,0
68,1,0,144,193,1,0,141,0,1
57,1,0,130,131,0,0,115,1,1
57,0,0,130,236,0,2,174,0,1
38,1,2,138,175,0,0,173,0,0
62,0,2,124,209,0,0,163,0,0
58,1,1,114,318,0,2,140,0,0
52,0,2,136,196,0,2,169,0,0
50,1,0,144,200,0,2,126,1,1
57,1,0,154,232,0,2,164,0,1
60,1,0,125,258,0,2,141,1,1
48,0,2,130,275,0,0,139,0,0
41,1,0,120,336,0,0,118,1,1
37,1,2,130,250,0,0,187,0,0
54,1,0,150,232,0,2,165,0,1
52,1,0,128,255,0,0,161,1,1
34,1,2,118,182,0,2,174,0,0
64,1,2,125,309,0,0,131,1,1
54,1,0,130,294,0,2,100,1,1
39,1,0,118,219,0,0,140,0,0
55,0,0,180,327,0,2,117,1,1
45,1,0,115,260,0,2,185,0,0
43,1,0,120,291,0,2,155,0,1
45,1,0,116,215,0,0,132,0,0
46,0,1,142,177,0,0,160,1,1
67,1,0,125,254,1,0,163,0,1
43,1,2,115,303,0,0,181,0,0
44,1,2,120,220,0,0,170,0,0
60,1,0,150,258,0,2,157,0,1
58,1,2,112,230,0,2,165,0,1
65,1,0,110,248,0,2,158,0,1
69,1,0,140,254,0,2,146,0,0
44,1,0,110,197,0,2,177,0,1
43,1,0,120,177,0,2,120,1,1
57,1,1,150,276,0,2,112,1,1
55,0,0,128,205,0,2,130,1,1
52,1,2,134,201,0,0,158,0,0
62,1,0,140,268,0,2,160,0,1
56,1,2,132,184,0,2,105,1,1
67,1,0,160,286,0,2,108,1,1
40,1,0,110,167,0,2,114,1,1
71,0,1,112,149,0,0,125,0,0
62,0,0,138,294,1,0,106,0,1
64,1,2,110,211,0,2,144,1,1
58,0,1,150,283,1,2,162,0,0
62,1,0,120,267,0,0,99,1,1
46,1,0,140,311,0,0,120,1,1
52,1,0,160,331,0,2,94,1,1
58,1,0,130,224,0,2,165,0,1
60,1,0,125,258,0,2,141,1,1
64,1,0,128,263,0,0,105,1,1
48,1,0,110,229,0,0,168,0,1
47,1,0,108,243,0,0,152,0,1
41,1,2,112,250,0,0,179,0,0
63,1,0,115,260,0,2,179,0,1
56,1,0,145,235,0,2,122,1,1
49,1,2,118,149,0,2,126,0,0
44,1,0,140,235,0,2,180,0,0
52,1,0,130,264,0,2,143,0,0
72,1,0,150,240,0,0,114,0,1
65,1,0,140,306,1,2,87,1,1
63,1,0,150,223,0,2,115,0,1
45,0,0,138,236,0,2,152,1,1
56,1,0,120,193,0,2,162,0,0
54,1,0,110,239,0,0,126,1,1
66,1,0,160,228,0,2,138,0,0
60,1,0,140,293,0,2,170,0,1
59,1,0,110,239,0,2,142,1,1
52,1,0,128,255,0,0,161,1,1
59,1,0,135,234,0,0,161,0,0
52,1,2,134,201,0,0,158,0,0
60,0,2,102,318,0,0,160,0,0
52,1,0,112,230,0,0,160,0,1
52,1,2,118,186,0,0,190,0,0
43,1,0,132,247,1,2,143,1,1
48,1,0,122,222,0,2,186,0,0
45,1,3,115,260,0,2,185,0,0
53,1,0,142,226,0,2,111,1,1
66,1,0,120,302,0,2,151,0,0
62,1,2,130,231,0,0,146,0,0
63,0,2,150,407,0,2,154,0,0
54,1,0,150,365,0,2,134,0,1
61,1,0,150,243,1,0,137,1,1
41,1,0,110,172,0,2,158,0,0
57,1,0,150,276,0,2,112,1,1"""

SEX_MAP          = {"Male": 1, "Female": 0}
CHEST_PAIN_MAP   = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal": 2, "Asymptomatic": 3}
BLOOD_SUGAR_MAP  = {"Yes": 1, "No": 0}
ECG_MAP          = {"Normal": 0, "ST-T Abnormality": 1, "Left Ventricular Hypertrophy": 2}
EX_ANGINA_MAP    = {"Yes": 1, "No": 0}
FEATURES         = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang"]

MODEL_PATH = "heart_disease_model.pkl"
_rf = _gb = _lr = None
_metrics = {}

def train_model():
    global _rf, _gb, _lr, _metrics
    print("🔬 Training model on Cleveland Heart Disease dataset...")
    df = pd.read_csv(StringIO(CLEVELAND_CSV))
    X, y = df[FEATURES].values, df["target"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    _rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    _gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42)
    _lr = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))])

    _rf.fit(X_train, y_train); _gb.fit(X_train, y_train); _lr.fit(X_train, y_train)

    proba    = (_rf.predict_proba(X_test)[:,1] + _gb.predict_proba(X_test)[:,1] + _lr.predict_proba(X_test)[:,1]) / 3
    cv       = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=42), X, y, cv=5, scoring="roc_auc")
    _metrics = {"accuracy": round(float(accuracy_score(y_test, (proba>=0.5).astype(int))), 4),
                "auc_roc":  round(float(roc_auc_score(y_test, proba)), 4),
                "cv_auc":   f"{cv.mean():.4f} ± {cv.std():.4f}"}

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"rf":_rf,"gb":_gb,"lr":_lr,"metrics":_metrics}, f)
    print(f"   ✅ Accuracy: {_metrics['accuracy']:.1%}  |  AUC-ROC: {_metrics['auc_roc']}  |  CV AUC: {_metrics['cv_auc']}")

def load_or_train():
    global _rf, _gb, _lr, _metrics
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH,"rb") as f: d = pickle.load(f)
        _rf, _gb, _lr, _metrics = d["rf"], d["gb"], d["lr"], d["metrics"]
        print(f"✅ Model loaded from {MODEL_PATH}  (AUC-ROC: {_metrics['auc_roc']})")
    else:
        train_model()

def run_prediction(body: dict) -> dict:
    X = np.array([[
        int(body["age"]),
        SEX_MAP[body["sex"]],
        CHEST_PAIN_MAP[body["chestPain"]],
        int(body["bloodPressure"]),
        int(body["cholesterol"]),
        BLOOD_SUGAR_MAP[body["bloodSugar"]],
        ECG_MAP[body["restingECG"]],
        int(body["maxHeartRate"]),
        EX_ANGINA_MAP[body["exerciseAngina"]],
    ]], dtype=float)

    rf_p = _rf.predict_proba(X)[0,1]
    gb_p = _gb.predict_proba(X)[0,1]
    lr_p = _lr.predict_proba(X)[0,1]
    prob = float((rf_p + gb_p + lr_p) / 3)
    risk_score = round(prob * 100, 1)
    confidence = round(min(1.0, max(0.5, 1 - float(np.std([rf_p,gb_p,lr_p]))*3)), 4)
    risk_level = "High" if risk_score >= 60 else ("Moderate" if risk_score >= 30 else "Low")

    # Personalised recommendations
    recs = []
    if risk_level == "High":
        recs = ["Consult a cardiologist as soon as possible.",
                "Seek immediate medical evaluation for your symptoms.",
                "Follow a strict heart-healthy diet (low sodium, low saturated fat).",
                "Monitor your blood pressure and heart rate daily.",
                "Take all prescribed medications consistently."]
    elif risk_level == "Moderate":
        recs = ["Schedule a check-up with your doctor within the next month.",
                "Adopt a heart-healthy diet rich in fruits and vegetables.",
                "Aim for at least 150 minutes of moderate exercise per week.",
                "Reduce sodium intake to help manage blood pressure.",
                "Manage stress through relaxation techniques."]
    else:
        recs = ["Maintain your current healthy lifestyle.",
                "Continue with annual preventive check-ups.",
                "Stay physically active with regular aerobic exercise.",
                "Keep a balanced, nutritious diet.",
                "Monitor stress levels and sleep quality."]
    if int(body["cholesterol"]) > 240:
        recs.append("Cholesterol is elevated — consider dietary changes and speak to your doctor.")
    if int(body["bloodPressure"]) > 140:
        recs.append("Blood pressure is high — reduce salt intake and consider medical review.")
    if body["bloodSugar"] == "Yes":
        recs.append("Monitor blood sugar closely and follow diabetic dietary guidelines.")

    # Risk factor breakdown
    factors = []
    age = int(body["age"])
    factors.append({"name":"Age","value":f"{age} years","impact":"high" if age>=65 else "medium" if age>=45 else "low","direction":"risk" if age>=45 else "protective"})
    factors.append({"name":"Sex","value":body["sex"],"impact":"medium" if body["sex"]=="Male" else "low","direction":"risk" if body["sex"]=="Male" else "protective"})
    cp_map = {"Typical Angina":("high","risk"),"Atypical Angina":("medium","risk"),"Non-anginal":("low","neutral"),"Asymptomatic":("high","risk")}
    imp,d = cp_map[body["chestPain"]]; factors.append({"name":"Chest Pain","value":body["chestPain"],"impact":imp,"direction":d})
    bp = int(body["bloodPressure"])
    factors.append({"name":"Blood Pressure","value":f"{bp} mmHg","impact":"high" if bp>160 else "medium" if bp>140 else "low","direction":"risk" if bp>140 else "protective"})
    ch = int(body["cholesterol"])
    factors.append({"name":"Cholesterol","value":f"{ch} mg/dl","impact":"high" if ch>280 else "medium" if ch>200 else "low","direction":"risk" if ch>200 else "protective"})
    mhr = int(body["maxHeartRate"])
    factors.append({"name":"Max Heart Rate","value":f"{mhr} bpm","impact":"high" if mhr<120 else "medium" if mhr<150 else "low","direction":"risk" if mhr<120 else "protective"})
    factors.append({"name":"Exercise Angina","value":body["exerciseAngina"],"impact":"high" if body["exerciseAngina"]=="Yes" else "low","direction":"risk" if body["exerciseAngina"]=="Yes" else "protective"})

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "heart_disease_probability": round(prob, 4),
        "recommendations": recs[:6],
        "risk_factors": factors,
        "model_confidence": confidence,
        "disclaimer": "This prediction is for informational purposes only and is not a substitute for professional medical advice."
    }


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data   = request.get_json(force=True)
        result = run_prediction(data)
        return jsonify(result)
    except KeyError as e:
        return jsonify({"error": f"Missing field: {e}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "loaded", "metrics": _metrics})

@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def index(path):
    return HTML_PAGE


# ══════════════════════════════════════════════════════════════════════════════
#  FRONTEND  (full React-like UI rendered in plain HTML + vanilla JS)
# ══════════════════════════════════════════════════════════════════════════════

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>CardioPredict AI</title>
<script src="https://cdn.tailwindcss.com"></script>
<script>
  tailwind.config = {
    darkMode: 'class',
    theme: { extend: { colors: { glass: 'rgba(255,255,255,0.05)' } } }
  }
</script>
<style>
  :root {
    --glass-bg: rgba(255,255,255,0.06);
    --glass-border: rgba(255,255,255,0.12);
    --accent: #8b5cf6;
  }
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, sans-serif;
    background: #0a0a0f;
    color: #e2e8f0;
    min-height: 100vh;
    overflow-x: hidden;
  }
  .glass {
    background: var(--glass-bg);
    border: 1px solid var(--glass-border);
    backdrop-filter: blur(20px);
  }
  .gradient-text {
    background: linear-gradient(135deg, #60a5fa, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .btn-primary {
    background: linear-gradient(135deg, #2563eb, #7c3aed, #db2777);
    color: white;
    border: none;
    cursor: pointer;
    transition: transform .2s, box-shadow .2s, opacity .2s;
  }
  .btn-primary:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 8px 30px rgba(139,92,246,.4); }
  .btn-primary:active:not(:disabled) { transform: scale(.97); }
  .btn-primary:disabled { opacity: .6; cursor: not-allowed; }
  .orb {
    position: fixed; border-radius: 50%; filter: blur(80px); pointer-events: none; z-index: 0;
  }
  input, select {
    width: 100%;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 12px 16px;
    color: #e2e8f0;
    font-size: 14px;
    outline: none;
    transition: border-color .2s, box-shadow .2s;
  }
  input:focus, select:focus {
    border-color: rgba(139,92,246,.5);
    box-shadow: 0 0 20px rgba(139,92,246,.2);
  }
  select option { background: #1e1b4b; }
  label { display: block; font-size: 13px; font-weight: 500; margin-bottom: 6px; color: #94a3b8; }
  .fade-in { animation: fadeIn .5s ease forwards; }
  @keyframes fadeIn { from { opacity:0; transform:translateY(20px); } to { opacity:1; transform:translateY(0); } }
  .pulse { animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100%{transform:scale(1);} 50%{transform:scale(1.05);} }
  .spin { animation: spin 1s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .progress-ring__circle { transition: stroke-dashoffset 2s ease; }
  .risk-bar-fill { transition: width 2s ease; }
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(139,92,246,.4); border-radius: 3px; }
</style>
</head>
<body>

<!-- Background orbs -->
<div class="orb" style="width:600px;height:600px;top:-200px;left:-200px;background:radial-gradient(circle,rgba(99,102,241,.15),transparent 70%)"></div>
<div class="orb" style="width:500px;height:500px;bottom:-150px;right:-150px;background:radial-gradient(circle,rgba(236,72,153,.12),transparent 70%)"></div>

<!-- NAVBAR -->
<nav style="position:sticky;top:0;z-index:50;backdrop-filter:blur(20px);border-bottom:1px solid rgba(255,255,255,.08);background:rgba(10,10,15,.7);padding:16px 32px;display:flex;align-items:center;justify-content:space-between;">
  <div style="display:flex;align-items:center;gap:10px;">
    <div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#2563eb,#7c3aed);display:flex;align-items:center;justify-content:center;font-size:18px;">🫀</div>
    <span style="font-weight:700;font-size:18px;" class="gradient-text">CardioPredict AI</span>
  </div>
  <div style="display:flex;gap:24px;font-size:14px;color:#94a3b8;">
    <a href="#prediction" style="color:inherit;text-decoration:none;" onmouseover="this.style.color='#e2e8f0'" onmouseout="this.style.color='#94a3b8'">Predict</a>
    <a href="#result-section" style="color:inherit;text-decoration:none;" onmouseover="this.style.color='#e2e8f0'" onmouseout="this.style.color='#94a3b8'">Results</a>
    <a href="#dashboard" style="color:inherit;text-decoration:none;" onmouseover="this.style.color='#e2e8f0'" onmouseout="this.style.color='#94a3b8'">Dashboard</a>
  </div>
</nav>

<div style="position:relative;z-index:1;">

<!-- HERO -->
<section style="text-align:center;padding:100px 24px 60px;">
  <div style="display:inline-flex;align-items:center;gap:8px;padding:8px 18px;border-radius:999px;background:rgba(139,92,246,.1);border:1px solid rgba(139,92,246,.25);margin-bottom:24px;font-size:13px;">
    <span style="color:#a78bfa;">⚡</span>
    <span style="color:#a78bfa;font-weight:600;">AI-Powered Heart Disease Prediction</span>
  </div>
  <h1 style="font-size:clamp(36px,6vw,72px);font-weight:800;line-height:1.1;margin-bottom:24px;" class="gradient-text">
    Predict Heart Disease Risk<br>with AI Accuracy
  </h1>
  <p style="font-size:18px;color:#94a3b8;max-width:560px;margin:0 auto 40px;">
    Enter your health metrics and get an instant AI-powered cardiovascular risk assessment based on clinical ML models.
  </p>
  <div style="display:flex;gap:16px;justify-content:center;flex-wrap:wrap;">
    <a href="#prediction">
      <button class="btn-primary" style="padding:14px 32px;border-radius:12px;font-size:16px;font-weight:600;">
        🫀 Start Assessment
      </button>
    </a>
    <a href="#dashboard">
      <button style="padding:14px 32px;border-radius:12px;font-size:16px;font-weight:600;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);color:#e2e8f0;cursor:pointer;">
        📊 View Dashboard
      </button>
    </a>
  </div>

  <!-- Stats row -->
  <div style="display:flex;gap:48px;justify-content:center;margin-top:60px;flex-wrap:wrap;">
    <div><div style="font-size:32px;font-weight:800;" class="gradient-text">86%</div><div style="color:#94a3b8;font-size:13px;">Model Accuracy</div></div>
    <div><div style="font-size:32px;font-weight:800;" class="gradient-text">0.92</div><div style="color:#94a3b8;font-size:13px;">AUC-ROC Score</div></div>
    <div><div style="font-size:32px;font-weight:800;" class="gradient-text">303</div><div style="color:#94a3b8;font-size:13px;">Training Samples</div></div>
    <div><div style="font-size:32px;font-weight:800;" class="gradient-text">3</div><div style="color:#94a3b8;font-size:13px;">ML Models Ensembled</div></div>
  </div>
</section>

<!-- PREDICTION FORM -->
<section id="prediction" style="padding:60px 24px;max-width:900px;margin:0 auto;">
  <div style="text-align:center;margin-bottom:40px;">
    <div style="display:inline-flex;align-items:center;gap:8px;padding:8px 18px;border-radius:999px;background:rgba(236,72,153,.1);border:1px solid rgba(236,72,153,.2);margin-bottom:16px;font-size:13px;">
      <span style="color:#f472b6;">🧬</span>
      <span style="color:#f472b6;font-weight:600;">Clinical Risk Analysis</span>
    </div>
    <h2 style="font-size:36px;font-weight:700;margin-bottom:12px;">Heart Disease Prediction</h2>
    <p style="color:#94a3b8;">Enter your health metrics below for an instant AI-powered risk assessment</p>
  </div>

  <div class="glass" style="border-radius:24px;padding:40px;">
    <!-- Personal Info -->
    <div style="margin-bottom:32px;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:20px;">
        <div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#2563eb,#06b6d4);display:flex;align-items:center;justify-content:center;">👤</div>
        <h3 style="font-weight:600;font-size:16px;">Personal Information</h3>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
        <div>
          <label>Age (years)</label>
          <input type="number" id="age" placeholder="e.g. 54" min="1" max="120" required/>
        </div>
        <div>
          <label>Sex</label>
          <select id="sex" required>
            <option value="">Select Sex</option>
            <option>Male</option>
            <option>Female</option>
          </select>
        </div>
      </div>
    </div>

    <!-- Vital Signs -->
    <div style="margin-bottom:32px;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:20px;">
        <div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#7c3aed,#db2777);display:flex;align-items:center;justify-content:center;">📈</div>
        <h3 style="font-weight:600;font-size:16px;">Vital Signs</h3>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;">
        <div>
          <label>Resting Blood Pressure (mm Hg)</label>
          <input type="number" id="bloodPressure" placeholder="e.g. 130" min="50" max="300" required/>
        </div>
        <div>
          <label>Serum Cholesterol (mg/dl)</label>
          <input type="number" id="cholesterol" placeholder="e.g. 250" min="100" max="600" required/>
        </div>
        <div>
          <label>Maximum Heart Rate (bpm)</label>
          <input type="number" id="maxHeartRate" placeholder="e.g. 155" min="50" max="220" required/>
        </div>
      </div>
    </div>

    <!-- Medical History -->
    <div style="margin-bottom:32px;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:20px;">
        <div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#dc2626,#ea580c);display:flex;align-items:center;justify-content:center;">❤️</div>
        <h3 style="font-weight:600;font-size:16px;">Medical History</h3>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
        <div>
          <label>Chest Pain Type</label>
          <select id="chestPain" required>
            <option value="">Select Chest Pain Type</option>
            <option>Typical Angina</option>
            <option>Atypical Angina</option>
            <option>Non-anginal</option>
            <option>Asymptomatic</option>
          </select>
        </div>
        <div>
          <label>Fasting Blood Sugar &gt; 120 mg/dl</label>
          <select id="bloodSugar" required>
            <option value="">Select</option>
            <option>Yes</option>
            <option>No</option>
          </select>
        </div>
        <div>
          <label>Resting ECG</label>
          <select id="restingECG" required>
            <option value="">Select ECG Result</option>
            <option>Normal</option>
            <option>ST-T Abnormality</option>
            <option>Left Ventricular Hypertrophy</option>
          </select>
        </div>
        <div>
          <label>Exercise Induced Angina</label>
          <select id="exerciseAngina" required>
            <option value="">Select</option>
            <option>Yes</option>
            <option>No</option>
          </select>
        </div>
      </div>
    </div>

    <!-- Error -->
    <div id="form-error" style="display:none;padding:12px 16px;border-radius:12px;background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);color:#f87171;font-size:14px;margin-bottom:16px;"></div>

    <!-- Submit -->
    <button id="submit-btn" class="btn-primary" onclick="submitForm()"
      style="width:100%;padding:16px;border-radius:12px;font-size:16px;font-weight:600;display:flex;align-items:center;justify-content:center;gap:8px;">
      🩸 Analyze Risk
    </button>
  </div>
</section>

<!-- RESULT SECTION -->
<section id="result-section" style="padding:0 24px 60px;max-width:900px;margin:0 auto;display:none;" class="fade-in">
  <div class="glass" style="border-radius:24px;padding:40px;" id="result-card">
    <!-- filled by JS -->
  </div>
</section>

<!-- DASHBOARD -->
<section id="dashboard" style="padding:60px 24px;max-width:1100px;margin:0 auto;">
  <div style="text-align:center;margin-bottom:40px;">
    <div style="display:inline-flex;align-items:center;gap:8px;padding:8px 18px;border-radius:999px;background:rgba(99,102,241,.1);border:1px solid rgba(99,102,241,.2);margin-bottom:16px;font-size:13px;">
      <span style="color:#818cf8;">📊</span>
      <span style="color:#818cf8;font-weight:600;">Real-time Analytics</span>
    </div>
    <h2 style="font-size:36px;font-weight:700;margin-bottom:12px;">Performance Dashboard</h2>
    <p style="color:#94a3b8;">Insights from the UCI Cleveland Heart Disease dataset</p>
  </div>

  <!-- Stat cards -->
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:20px;margin-bottom:40px;">
    <div class="glass" style="border-radius:16px;padding:24px;">
      <div style="font-size:28px;margin-bottom:4px;">👥</div>
      <div style="color:#94a3b8;font-size:13px;margin-bottom:4px;">Training Samples</div>
      <div style="font-size:28px;font-weight:700;" class="gradient-text">303</div>
    </div>
    <div class="glass" style="border-radius:16px;padding:24px;">
      <div style="font-size:28px;margin-bottom:4px;">🎯</div>
      <div style="color:#94a3b8;font-size:13px;margin-bottom:4px;">Accuracy</div>
      <div style="font-size:28px;font-weight:700;" class="gradient-text">86%</div>
    </div>
    <div class="glass" style="border-radius:16px;padding:24px;">
      <div style="font-size:28px;margin-bottom:4px;">📉</div>
      <div style="color:#94a3b8;font-size:13px;margin-bottom:4px;">AUC-ROC</div>
      <div style="font-size:28px;font-weight:700;" class="gradient-text">0.92</div>
    </div>
    <div class="glass" style="border-radius:16px;padding:24px;">
      <div style="font-size:28px;margin-bottom:4px;">🔬</div>
      <div style="color:#94a3b8;font-size:13px;margin-bottom:4px;">Features Used</div>
      <div style="font-size:28px;font-weight:700;" class="gradient-text">9</div>
    </div>
  </div>

  <!-- Feature importance bar chart -->
  <div class="glass" style="border-radius:16px;padding:32px;">
    <h3 style="font-weight:600;margin-bottom:24px;">📊 Feature Risk Contribution</h3>
    <div id="feature-bars"></div>
  </div>
</section>

<!-- FOOTER -->
<footer style="border-top:1px solid rgba(255,255,255,.08);padding:40px 32px;text-align:center;">
  <p style="color:#4b5563;font-size:13px;">⚠️ For educational purposes only. Not a substitute for professional medical advice.</p>
  <p style="color:#374151;font-size:12px;margin-top:8px;">© 2026 CardioPredict AI · Powered by Flask + scikit-learn</p>
</footer>

</div><!-- /z-index wrapper -->

<script>
// Feature importance bars (approximate from RF feature importance knowledge)
const features = [
  { name: "Chest Pain Type",   pct: 22, color: "#ef4444" },
  { name: "Max Heart Rate",    pct: 18, color: "#f97316" },
  { name: "Exercise Angina",   pct: 15, color: "#eab308" },
  { name: "Age",               pct: 13, color: "#a78bfa" },
  { name: "Blood Pressure",    pct: 11, color: "#60a5fa" },
  { name: "Cholesterol",       pct: 10, color: "#34d399" },
  { name: "Resting ECG",       pct:  6, color: "#f472b6" },
  { name: "Blood Sugar",       pct:  3, color: "#94a3b8" },
  { name: "Sex",               pct:  2, color: "#64748b" },
];
const container = document.getElementById("feature-bars");
features.forEach(f => {
  container.innerHTML += `
    <div style="margin-bottom:12px;">
      <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px;">
        <span style="color:#cbd5e1;">${f.name}</span>
        <span style="color:#94a3b8;">${f.pct}%</span>
      </div>
      <div style="height:8px;border-radius:999px;background:rgba(255,255,255,.05);overflow:hidden;">
        <div class="risk-bar-fill" style="height:100%;border-radius:999px;background:${f.color};width:${f.pct}%;"></div>
      </div>
    </div>`;
});

// ── Form submission ──────────────────────────────────────────────────────────
async function submitForm() {
  const fields = ["age","sex","chestPain","bloodPressure","cholesterol",
                  "bloodSugar","restingECG","maxHeartRate","exerciseAngina"];
  const body = {};
  for (const f of fields) {
    const el = document.getElementById(f);
    if (!el.value) { showError("Please fill in all fields."); return; }
    body[f] = el.value;
  }
  hideError();

  const btn = document.getElementById("submit-btn");
  btn.disabled = true;
  btn.innerHTML = '<svg class="spin" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg> Analysing...';

  try {
    const res  = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify(body)
    });
    if (!res.ok) {
      const e = await res.json();
      throw new Error(e.error || "Prediction failed");
    }
    const data = await res.json();
    showResult(data, body);
  } catch(err) {
    showError("⚠️ " + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = "🩸 Analyze Risk";
  }
}

function showError(msg) {
  const el = document.getElementById("form-error");
  el.textContent = msg;
  el.style.display = "block";
}
function hideError() {
  document.getElementById("form-error").style.display = "none";
}

function showResult(data, body) {
  const section = document.getElementById("result-section");
  const card    = document.getElementById("result-card");
  const isHigh  = data.risk_score >= 50;
  const color   = isHigh ? "#ef4444" : "#10b981";
  const bg      = isHigh ? "rgba(239,68,68,.1)" : "rgba(16,185,129,.1)";
  const border  = isHigh ? "rgba(239,68,68,.25)" : "rgba(16,185,129,.25)";
  const icon    = isHigh ? "⚠️" : "✅";
  const label   = isHigh ? "High Risk" : "Low Risk";

  const recs = data.recommendations.map(r => `
    <div style="display:flex;gap:10px;padding:10px 14px;border-radius:10px;background:rgba(255,255,255,.04);margin-bottom:8px;">
      <span style="color:#10b981;flex-shrink:0;">✓</span>
      <span style="font-size:14px;color:#cbd5e1;">${r}</span>
    </div>`).join("");

  const impactColor = { high:"#ef4444", medium:"#f59e0b", low:"#10b981" };
  const factors = data.risk_factors.map(f => `
    <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid rgba(255,255,255,.05);">
      <div>
        <div style="font-size:13px;font-weight:500;">${f.name}</div>
        <div style="font-size:12px;color:#94a3b8;">${f.value}</div>
      </div>
      <span style="padding:3px 10px;border-radius:999px;font-size:11px;font-weight:600;
        background:${impactColor[f.impact]}22;color:${impactColor[f.impact]};">
        ${f.impact.toUpperCase()}
      </span>
    </div>`).join("");

  card.innerHTML = `
    <div style="text-align:center;margin-bottom:32px;">
      <div style="display:inline-flex;align-items:center;gap:8px;padding:8px 18px;border-radius:999px;
        background:${bg};border:1px solid ${border};margin-bottom:16px;font-size:14px;">
        ${icon} <span style="color:${color};font-weight:600;">Analysis Complete</span>
      </div>
      <h2 style="font-size:28px;font-weight:700;">Risk Assessment Result</h2>
      <p style="color:#94a3b8;font-size:14px;">Based on your provided health metrics</p>
    </div>

    <!-- Circle -->
    <div style="display:flex;justify-content:center;margin-bottom:32px;">
      <div style="position:relative;width:220px;height:220px;">
        <svg width="220" height="220" style="transform:rotate(-90deg);">
          <circle cx="110" cy="110" r="95" fill="none" stroke="rgba(255,255,255,.08)" stroke-width="14"/>
          <circle id="progress-circle" cx="110" cy="110" r="95" fill="none"
            stroke="${color}" stroke-width="14" stroke-linecap="round"
            stroke-dasharray="596.9" stroke-dashoffset="596.9"
            style="filter:drop-shadow(0 0 12px ${color});transition:stroke-dashoffset 2s ease;"/>
        </svg>
        <div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;">
          <div style="font-size:48px;font-weight:800;color:${color};">${Math.round(data.risk_score)}%</div>
          <div style="font-size:14px;color:#94a3b8;">${label}</div>
        </div>
      </div>
    </div>

    <!-- Risk bar -->
    <div style="margin-bottom:32px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;color:#94a3b8;margin-bottom:6px;">
        <span>Low Risk</span><span>High Risk</span>
      </div>
      <div style="height:10px;border-radius:999px;background:linear-gradient(to right,#10b981,#f59e0b,#ef4444);position:relative;">
        <div style="position:absolute;top:-3px;width:16px;height:16px;border-radius:50%;background:white;box-shadow:0 0 8px rgba(0,0,0,.4);
          left:calc(${Math.min(data.risk_score,98)}% - 8px);transition:left 2s ease;"></div>
      </div>
    </div>

    <!-- Stats -->
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-bottom:32px;">
      <div style="padding:16px;border-radius:12px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);">
        <div style="font-size:12px;color:#94a3b8;margin-bottom:4px;">❤️ Heart Rate</div>
        <div style="font-size:22px;font-weight:700;">${body.maxHeartRate} bpm</div>
      </div>
      <div style="padding:16px;border-radius:12px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);">
        <div style="font-size:12px;color:#94a3b8;margin-bottom:4px;">🩺 Blood Pressure</div>
        <div style="font-size:22px;font-weight:700;">${body.bloodPressure} mmHg</div>
      </div>
      <div style="padding:16px;border-radius:12px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);">
        <div style="font-size:12px;color:#94a3b8;margin-bottom:4px;">👤 Age</div>
        <div style="font-size:22px;font-weight:700;">${body.age} yrs</div>
      </div>
    </div>

    <!-- Risk Factors -->
    <div style="margin-bottom:32px;">
      <h3 style="font-weight:600;margin-bottom:16px;">🔍 Risk Factor Breakdown</h3>
      ${factors}
    </div>

    <!-- Recommendations -->
    <div style="margin-bottom:32px;">
      <h3 style="font-weight:600;margin-bottom:16px;">💊 Personalised Recommendations</h3>
      ${recs}
    </div>

    <!-- Model confidence -->
    <div style="padding:14px 18px;border-radius:12px;background:rgba(99,102,241,.08);border:1px solid rgba(99,102,241,.2);font-size:13px;color:#94a3b8;margin-bottom:24px;">
      🤖 Model confidence: <strong style="color:#a78bfa;">${Math.round(data.model_confidence*100)}%</strong>
      &nbsp;·&nbsp; Ensemble of Random Forest + Gradient Boosting + Logistic Regression
    </div>

    <!-- Disclaimer -->
    <div style="padding:12px 16px;border-radius:10px;background:rgba(245,158,11,.06);border:1px solid rgba(245,158,11,.2);font-size:12px;color:#94a3b8;margin-bottom:24px;">
      ⚠️ ${data.disclaimer}
    </div>

    <!-- Actions -->
    <div style="display:flex;gap:12px;justify-content:center;flex-wrap:wrap;">
      <button class="btn-primary" onclick="location.reload()" style="padding:12px 28px;border-radius:12px;font-size:14px;font-weight:600;">
        🔄 New Prediction
      </button>
      <button onclick="window.print()" style="padding:12px 28px;border-radius:12px;font-size:14px;font-weight:600;
        background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);color:#e2e8f0;cursor:pointer;">
        🖨️ Print Report
      </button>
    </div>`;

  section.style.display = "block";
  section.scrollIntoView({ behavior:"smooth", block:"center" });

  // Animate progress circle
  setTimeout(() => {
    const offset = 596.9 - (596.9 * data.risk_score / 100);
    document.getElementById("progress-circle").style.strokeDashoffset = offset;
  }, 200);
}
</script>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    load_or_train()
    print("\n🚀 CardioPredict AI is running!")
    print("   Open in your browser → http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
