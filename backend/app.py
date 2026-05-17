from flask import Flask, request, jsonify
from flask_cors import CORS
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)
@app.route('/')
def home():
    return "Backend is running successfully!"
def extract_text(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

def calculate_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(score * 100, 2)

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['resume']
    jd = request.form['job_description']

    resume_text = extract_text(file)
    score = calculate_score(resume_text, jd)

    return jsonify({"score": score})

if __name__ == '__main__':
    app.run(debug=True)