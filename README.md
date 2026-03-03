# 🚀 AI Resume Screening & Candidate Ranking System

A simple NLP‑powered pipeline for matching resumes with job descriptions.  
It demonstrates data preparation, text cleaning, skill extraction and a Streamlit front‑end that lets you:

* choose a job description,
* upload new resumes (PDF/DOCX),
* compute cosine‑similarity scores between the job and all resumes,
* rank and visualise the top candidates,
* and highlight skills / missing skills.

---

## 📁 Repository structure

```
.
├── app/
│   └── streamlit_app.py            ← interactive web UI
├── data/
│   ├── monster_com-job_sample.csv  ← raw job data
│   ├── Resume.csv                  ← raw resume data
│   ├── processed_jobs.pkl          ← cleaned jobs (pickle)
│   ├── processed_resumes.pkl       ← cleaned resumes (pickle)
│   └── vardata/…                   ← sample per‑category folders
├── models/                         ← (empty – for future models)
├── notebooks/
│   └── 01_data_understanding.ipynb ← exploratory/preprocessing notebook
├── requirements.txt                ← Python dependencies
└── src/
    ├── preprocessing.py            ← text cleaning utilities
    ├── skill_extractor.py          ← simple rule‑based skill finder
    ├── ranker.py                   ← placeholder for ranking logic
    ├── scorer.py                   ← placeholder for scoring logic
```

> **Note:** `ranker.py` and `scorer.py` are currently empty stubs.

---

## ✅ Features

1. **Data preprocessing**  
   * cleans text (removes URLs, emails, numbers, non‑letters),
   * lemmatises with spaCy, removes stop words.

2. **Skill extraction**  
   * dictionary‑based lookup for common technical/data skills.

3. **Vectorisation & similarity**  
   * TF‑IDF vectoriser saved to vectorizer.pkl,
   * cosine similarity to score resumes against a chosen job.

4. **Streamlit app**  
   * browse job postings,
   * upload new resumes (PDF/DOCX),
   * view top‑5 matches with scores and skills,
   * simple bar‑chart of match percentages.

---

## 🛠️ Setup

1. **Create virtual environment**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Prepare data**

   The notebook 01_data_understanding.ipynb contains the data‑prep pipeline:

   * read `Resume.csv` and `monster_com-job_sample.csv`
   * sample, clean and lemmatise text using `src/preprocessing.clean_text`
   * extract skills with `src/skill_extractor.extract_skills`
   * generate `combined_text` and build a `TfidfVectorizer`
   * save processed data and the vectoriser to data

   You can run the notebook end‑to‑end (or manually adapt its cells) to regenerate the `.pkl` files.

3. **Run the Streamlit UI**

   ```powershell
   cd app
   streamlit run streamlit_app.py
   ```

   The app will load pickles from `../data` and allow you to interactively match resumes.

---

## 📂 Data description

* **Raw files**

  * Resume.csv – candidate resumes with category labels.
  * monster_com-job_sample.csv – sample job postings.

* **Processed files**

  * `processed_resumes.pkl` / `processed_jobs.pkl` – cleaned, lemmatised data with added
    `skills` and `combined_text` columns.
  * `vectorizer.pkl` – TF‑IDF vectoriser fitted on resume text.

---

## 🧩 Core modules

| File | Responsibility |
|------|----------------|
| preprocessing.py | Cleans text and lemmatises using spaCy |
| skill_extractor.py | Finds a fixed set of skills in text |
| ranker.py | (future) ranking algorithms |
| scorer.py | (future) scoring utilities |

---

## 📈 Extending the project

* **Improve ranking** – populate `ranker.py` with advanced matching logic.
* **Train models** – use models to store ML models (e.g. classification/regression).
* **Add more skills** – expand `SKILLS` in skill_extractor.py or make it configurable.
* **Database / API** – replace pickle files with a persistent store and REST interface.

---

## 📌 Tips

* Data cleaning uses spaCy’s **`en_core_web_sm`** model; make sure it’s installed:
  ```bash
  python -m spacy download en_core_web_sm
  ```
* Uploaded resumes are processed at runtime, not stored permanently.

---
