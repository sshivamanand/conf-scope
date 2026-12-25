from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import re
import string
import tempfile
from functools import lru_cache

from similar import bp as similar_bp

app = Flask(__name__)
CORS(app)
app.register_blueprint(similar_bp)


# The original acceptance model. The app no longer shows it: a model given only
# the publication year does nearly as well on its data (see ml/README.md).
# It loads on first use because it needs tensorflow and PyPDF2, which
# requirements.txt does not include.
@lru_cache(maxsize=1)
def acceptance_model():
    import joblib
    from tensorflow.keras.models import load_model

    return (
        load_model("models/conf_scope_model.h5"),
        joblib.load("models/tfidf_vectorizer.pkl"),
        joblib.load("models/label_encoder.pkl"),
    )

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def parse_pdf(filepath):
    import PyPDF2

    with open(filepath, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + " "
    text = text.strip()
    lines = text.split("\n")
    title = lines[0] if lines else "Unknown Title"
    words = text.split()
    intro = " ".join(words[0:300]) if len(words) > 300 else text
    return title, intro

def predict_conference(title, intro):
    model, vectorizer, label_encoder = acceptance_model()
    text = clean_text(f"{title} {intro}")
    vec = vectorizer.transform([text]).toarray()
    probs = model.predict(vec, verbose=0)[0]
    labels = label_encoder.classes_
    result = {labels[i]: round(float(probs[i]), 3) for i in range(len(labels))}
    return result

@app.route('/')
def home():
    return "Flask server is running!"

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in request'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        with tempfile.TemporaryDirectory() as folder:
            filepath = os.path.join(folder, 'paper.pdf')
            file.save(filepath)
            title, intro = parse_pdf(filepath)
        prediction = predict_conference(title, intro)
    except ImportError as exc:
        return jsonify({'error': f'The old acceptance model needs {exc.name}, which is not installed.'}), 503

    return jsonify({
        'filename': file.filename,
        'title': title,
        'intro_snippet': intro[:300],
        'prediction': prediction
    }), 200

if __name__ == '__main__':
    app.run(port=int(os.environ.get('PORT', 5001)), debug=os.environ.get('FLASK_DEBUG') == '1')
