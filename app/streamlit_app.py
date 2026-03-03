import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import PyPDF2
import docx

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="AI Resume Screening System",
    layout="wide"
)

# ---------- CUSTOM SKY BLUE THEME ----------
st.markdown("""
<style>
body {
    background-color: #e6f7ff;
}
.stApp {
    background-color: #e6f7ff;
}
.big-title {
    font-size:40px !important;
    font-weight:700;
    color:#003366;
}
.card {
    background-color: white;
    padding:20px;
    border-radius:15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    margin-bottom:15px;
    transition: transform 0.2s;
}
.card:hover {
    transform: scale(1.02);
}
.skill-box {
    background-color:#f0f9ff;
    padding:10px;
    border-radius:10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="big-title">🚀 AI Resume Screening & Candidate Ranking System</p>', unsafe_allow_html=True)
st.write("Automatically match resumes with job descriptions using NLP.")

# ---------- LOAD DATA ----------
BASE_DIR = Path(__file__).resolve().parent.parent

@st.cache_data
def load_data():
    resumes = pd.read_pickle(BASE_DIR / "data/processed_resumes.pkl")
    jobs = pd.read_pickle(BASE_DIR / "data/processed_jobs.pkl")
    vectorizer = joblib.load(BASE_DIR / "data/vectorizer.pkl")
    return resumes, jobs, vectorizer

resumes, jobs, vectorizer = load_data()

# ---------- VECTORIZE EXISTING DATA ----------
resume_vectors = vectorizer.transform(resumes['combined_text'])
job_vectors = vectorizer.transform(jobs['combined_text'])

# ---------- JOB SELECTION ----------
st.sidebar.header("💼 Select Job Role")

job_index = st.sidebar.selectbox(
    "Choose a job",
    jobs.index,
    format_func=lambda x: jobs.loc[x, 'job_title']
)

selected_job = jobs.loc[job_index]

st.subheader("📄 Job Description")
st.write(selected_job['job_description'][:800] + "...")

# ============================================================
# 🔥 FEATURE 1: RESUME UPLOAD (PDF / DOCX)
# ============================================================

st.sidebar.markdown("---")
st.sidebar.header("📤 Upload New Resumes")

uploaded_files = st.sidebar.file_uploader(
    "Upload Resume Files (PDF or DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return "\n".join([para.text for para in doc.paragraphs])

uploaded_resumes = []

if uploaded_files:
    for file in uploaded_files:
        if file.type == "application/pdf":
            text = extract_text_from_pdf(file)
        else:
            text = extract_text_from_docx(file)

        uploaded_resumes.append({
            "name": file.name,
            "combined_text": text,
            "skills": [],
            "category": "Uploaded Resume"
        })

# Combine dataset resumes + uploaded resumes
if uploaded_resumes:
    uploaded_df = pd.DataFrame(uploaded_resumes)
    all_resumes = pd.concat([resumes, uploaded_df], ignore_index=True)
else:
    all_resumes = resumes

all_resume_vectors = vectorizer.transform(all_resumes['combined_text'])

# ============================================================
# 🔥 SIMILARITY CALCULATION
# ============================================================

similarity_scores = cosine_similarity(
    job_vectors[job_index],
    all_resume_vectors
).flatten()

top_indices = similarity_scores.argsort()[-5:][::-1]

st.divider()
st.header("🏆 Top Matching Candidates")

# ============================================================
# 🔥 FEATURE 2: MULTIPLE RESUME RANKING DISPLAY
# ============================================================

results = []

for rank, idx in enumerate(top_indices, start=1):
    candidate = all_resumes.iloc[idx]
    score = similarity_scores[idx] * 100

    job_skills = set(selected_job['skills'])
    candidate_skills = set(candidate.get('skills', []))
    missing_skills = job_skills - candidate_skills

    results.append({
        "Rank": rank,
        "Candidate": candidate.get('name', f"Candidate {idx}"),
        "Score (%)": round(score, 2)
    })

    st.markdown(f"""
    <div class="card">
        <h3>#{rank} Candidate — Match Score: {score:.2f}%</h3>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="skill-box">', unsafe_allow_html=True)
        st.write("✅ **Candidate Skills:**")
        st.write(", ".join(candidate_skills) if candidate_skills else "No skills found")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="skill-box">', unsafe_allow_html=True)
        st.write("⚠️ **Missing Skills:**")
        st.write(", ".join(missing_skills) if missing_skills else "None 🎉")
        st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("View Resume Category"):
        st.write(candidate.get('category', "Not Available"))

    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# 🔥 FEATURE 3: VISUALIZATION CHART
# ============================================================

st.divider()
st.subheader("📊 Candidate Match Score Visualization")

results_df = pd.DataFrame(results)

st.bar_chart(results_df.set_index("Candidate")["Score (%)"])