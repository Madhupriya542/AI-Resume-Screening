from datetime import datetime, UTC
import os
import re
from uuid import uuid4

from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import or_

from resume_parser import extract_resume_data

# Optional spaCy for lemmatization/NER. If the model isn't installed, we fall back.
try:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "textcat"])
    except Exception:
        # model not downloaded; try generic load which may still fail
        try:
            nlp = spacy.load("en", disable=["parser", "textcat"])
        except Exception:
            nlp = None
except Exception:
    nlp = None

# Simple in-memory cache for job vectors
_job_vector_cache = {
    "job_ids": None,
    "vectorizer": None,
    "job_matrix": None,
}

# Disk cache location
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
JOB_IDS_PATH = os.path.join(CACHE_DIR, "job_ids.pkl")
VECTORIZER_PATH = os.path.join(CACHE_DIR, "vectorizer.joblib")
JOB_MATRIX_PATH = os.path.join(CACHE_DIR, "job_matrix.joblib")


def load_job_cache_from_disk():
    try:
        import joblib
        if os.path.exists(JOB_IDS_PATH) and os.path.exists(VECTORIZER_PATH) and os.path.exists(JOB_MATRIX_PATH):
            job_ids = joblib.load(JOB_IDS_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            job_matrix = joblib.load(JOB_MATRIX_PATH)
            _job_vector_cache.update({
                "job_ids": job_ids,
                "vectorizer": vectorizer,
                "job_matrix": job_matrix,
            })
    except Exception:
        # ignore disk cache failures
        pass


def save_job_cache_to_disk(job_ids, vectorizer, job_matrix):
    try:
        import joblib
        joblib.dump(job_ids, JOB_IDS_PATH)
        joblib.dump(vectorizer, VECTORIZER_PATH)
        joblib.dump(job_matrix, JOB_MATRIX_PATH)
    except Exception:
        pass


def remove_job_cache_from_disk():
    for p in (JOB_IDS_PATH, VECTORIZER_PATH, JOB_MATRIX_PATH):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


# try to load cache at startup
load_job_cache_from_disk()


def preprocess_text(text: str) -> str:
    if not text:
        return ""
    if nlp:
        doc = nlp(text)
        tokens = [t.lemma_.lower() for t in doc if not t.is_stop and t.is_alpha]
        return " ".join(tokens)
    # fallback
    return " ".join([w.lower() for w in re.findall(r"[a-zA-Z]{2,}", text)])


def compute_resume_ranking(resume_data, jobs):
    """Compute a composite resume ranking score (0-100) based on skills, experience, education."""
    score = 0
    
    # Skills score (max 40)
    num_skills = len(resume_data.get("skills", []))
    skills_score = min(40, num_skills * 5)
    score += skills_score
    
    # Experience score (max 30)
    exp_years = resume_data.get("experience_years", [])
    if exp_years:
        max_exp = max(exp_years)
        exp_score = min(30, max_exp * 3)
    else:
        exp_score = 5
    score += exp_score
    
    # Education score (max 20)
    num_edu = len(resume_data.get("education", []))
    edu_score = min(20, num_edu * 10)
    score += edu_score
    
    # Completeness bonus (max 10)
    completeness = 0
    if resume_data.get("email"):
        completeness += 3
    if resume_data.get("phone"):
        completeness += 3
    if resume_data.get("keywords"):
        completeness += 4
    score += completeness
    
    return min(100, score)


def generate_improvement_suggestions(resume_data, jobs):
    """Generate personalized improvement suggestions for the resume."""
    suggestions = []
    
    # Skill gaps
    all_job_skills = set()
    for job in jobs:
        job_skills = [s.strip().lower() for s in re.split(r'[,/;|]', job.skills_required or '') if s.strip()]
        all_job_skills.update(job_skills)
    
    resume_skills = set([s.lower() for s in resume_data.get("skills", [])])
    missing_skills = list(all_job_skills - resume_skills)[:5]
    
    if missing_skills:
        suggestions.append({
            "type": "skills",
            "title": "Add High-Demand Skills",
            "message": f"Consider adding: {', '.join(missing_skills)}. These are in demand across open roles.",
        })
    elif not resume_skills:
        suggestions.append({
            "type": "skills",
            "title": "Highlight Your Skills",
            "message": "No technical skills detected. Add a skills section with tools, languages, and frameworks you know.",
        })
    
    # Contact info
    if not resume_data.get("email"):
        suggestions.append({
            "type": "contact",
            "title": "Add Email Address",
            "message": "Make sure your email is clearly visible at the top of your resume.",
        })
    
    if not resume_data.get("phone"):
        suggestions.append({
            "type": "contact",
            "title": "Add Phone Number",
            "message": "Include a phone number so recruiters can reach you directly.",
        })
    
    return suggestions


def build_job_vector_cache(jobs):
    job_ids = [j.id for j in jobs]
    if _job_vector_cache["job_ids"] == job_ids and _job_vector_cache["vectorizer"] is not None:
        return

    job_texts = [
        " ".join([j.title or "", j.description or "", j.skills_required or "", j.experience_required or ""])
        for j in jobs
    ]
    job_texts_proc = [preprocess_text(t) for t in job_texts]
    if not job_texts_proc:
        _job_vector_cache.update({"job_ids": job_ids, "vectorizer": None, "job_matrix": None})
        return

    vectorizer = TfidfVectorizer(stop_words="english")
    job_matrix = vectorizer.fit_transform(job_texts_proc)
    _job_vector_cache.update({
        "job_ids": job_ids,
        "vectorizer": vectorizer,
        "job_matrix": job_matrix,
    })
    # persist to disk for quicker restarts
    try:
        save_job_cache_to_disk(job_ids, vectorizer, job_matrix)
    except Exception:
        pass


def invalidate_job_cache():
    _job_vector_cache.update({"job_ids": None, "vectorizer": None, "job_matrix": None})
    remove_job_cache_from_disk()

app = Flask(__name__)
app.config.from_object("config")
app.secret_key = os.getenv("SECRET_KEY") or os.urandom(24)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

db = SQLAlchemy(app)

class JobPosting(db.Model):
    __tablename__ = "job_postings"

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text, nullable=False)
    skills_required = db.Column(db.String(500), nullable=False)
    experience_required = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(UTC))


class JobApplication(db.Model):
    __tablename__ = "job_applications"

    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.Integer, db.ForeignKey("job_postings.id"), nullable=False)
    resume_filename = db.Column(db.String(255), nullable=False)
    candidate_email = db.Column(db.String(255))
    candidate_phone = db.Column(db.String(50))
    score = db.Column(db.Float, nullable=False, default=0)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(UTC))
    job = db.relationship("JobPosting", backref=db.backref("applications", lazy=True))

with app.app_context():
    db.create_all()

@app.route('/')
def home():
    jobs = JobPosting.query.order_by(JobPosting.created_at.desc()).limit(5).all()
    return render_template("home.html", jobs=jobs)

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files.get("resume")
        if not file:
            flash("Please upload a resume file.", "error")
            return render_template("upload_resume.html")

        supplied_filename = secure_filename(file.filename)
        if not supplied_filename:
            flash("Please provide a valid resume filename.", "error")
            return render_template("upload_resume.html")
        if not supplied_filename.lower().endswith(".pdf"):
            flash("Only PDF resume files are supported.", "error")
            return render_template("upload_resume.html")

        filename = f"{uuid4().hex}_{supplied_filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        try:
            resume_data = extract_resume_data(filepath)
        except Exception:
            if os.path.exists(filepath):
                os.remove(filepath)
            flash("The resume PDF could not be read. Please upload a valid, text-readable PDF.", "error")
            return render_template("upload_resume.html")

        if not resume_data.get("text", "").strip():
            if os.path.exists(filepath):
                os.remove(filepath)
            flash("No readable text was found in the PDF.", "error")
            return render_template("upload_resume.html")

        jobs = JobPosting.query.order_by(JobPosting.created_at.desc()).all()
        
        # compute resume ranking and suggestions
        resume_ranking = compute_resume_ranking(resume_data, jobs)
        improvement_suggestions = generate_improvement_suggestions(resume_data, jobs)
        
        if jobs:
            # ensure cached job vectors exist and are up-to-date
            build_job_vector_cache(jobs)

            resume_text_proc = preprocess_text(resume_data.get("text", ""))

            if _job_vector_cache["vectorizer"] is None or _job_vector_cache["job_matrix"] is None:
                # fallback to fitting on resume + jobs (rare)
                job_texts = [
                    " ".join([job.title or "", job.description or "", job.skills_required or "", job.experience_required or ""])
                    for job in jobs
                ]
                corpus = [resume_data["text"]] + job_texts
                vectorizer = TfidfVectorizer(stop_words="english")
                tfidf_matrix = vectorizer.fit_transform(corpus)
                cosine_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
                feature_names = vectorizer.get_feature_names_out()
                resume_vec = tfidf_matrix[0].toarray().flatten()
                job_vecs = tfidf_matrix[1:].toarray()
            else:
                vectorizer = _job_vector_cache["vectorizer"]
                job_matrix = _job_vector_cache["job_matrix"]
                resume_vec = vectorizer.transform([resume_text_proc]).toarray().flatten()
                job_vecs = job_matrix.toarray()
                cosine_scores = cosine_similarity([resume_vec], job_vecs).flatten()
                feature_names = vectorizer.get_feature_names_out()

            # build explanations per job: skills overlap and top contributing terms
            resume_skills = [s.lower() for s in resume_data.get("skills", [])]

            matched = []
            for idx, (job, score) in enumerate(zip(jobs, cosine_scores)):
                # normalize job skills (split on common separators)
                job_skill_list = [s.strip().lower() for s in re.split(r'[,/;|]', job.skills_required or '') if s.strip()]

                skills_overlap = [s for s in resume_skills if s in job_skill_list]

                # compute a simple skill-match score (Jaccard-ish w.r.t job skills)
                if job_skill_list:
                    skill_score = len(skills_overlap) / float(len(set(job_skill_list)))
                else:
                    skill_score = 0.0

                # combine cosine similarity and skill_score for final ranking
                # weights can be tuned later
                final_score = 0.75 * float(score) + 0.25 * float(skill_score)

                # term-level contribution: elementwise product between resume and job TF-IDF vectors
                term_scores = resume_vec * job_vecs[idx]
                top_indices = term_scores.argsort()[::-1]
                top_terms = []
                for ti in top_indices:
                    if term_scores[ti] <= 0:
                        continue
                    top_terms.append((feature_names[ti], float(term_scores[ti])))
                    if len(top_terms) >= 6:
                        break

                matched.append({
                    "job": job,
                    "score": round(float(final_score) * 100, 1),
                    "raw_cosine": round(float(score) * 100, 1),
                    "skill_score": round(float(skill_score) * 100, 1),
                    "explanation": {
                        "skills_overlap": skills_overlap,
                        "top_terms": [(t, round(v, 6)) for t, v in top_terms],
                    },
                })

            matched_jobs = sorted(matched, key=lambda x: x["score"], reverse=True)
        else:
            matched_jobs = []

        return render_template(
            "upload_resume.html",
            resume=resume_data,
            matched_jobs=matched_jobs,
            resume_ranking=resume_ranking,
            improvement_suggestions=improvement_suggestions,
            resume_filename=filename,
        )

    return render_template("upload_resume.html")

@app.route("/jobs")
def list_jobs():
    query = request.args.get("q", "").strip()
    experience = request.args.get("experience", "").strip()

    jobs_query = JobPosting.query
    if query:
        pattern = f"%{query}%"
        jobs_query = jobs_query.filter(
            or_(
                JobPosting.title.ilike(pattern),
                JobPosting.description.ilike(pattern),
                JobPosting.skills_required.ilike(pattern),
            )
        )
    if experience:
        jobs_query = jobs_query.filter(JobPosting.experience_required.ilike(f"%{experience}%"))

    jobs = jobs_query.order_by(JobPosting.created_at.desc()).all()
    return render_template("jobs.html", jobs=jobs, query=query, experience=experience)


@app.route("/jobs/<int:job_id>/apply", methods=["POST"])
def apply_to_job(job_id):
    job = db.session.get(JobPosting, job_id)
    if not job:
        flash("Job posting not found.", "error")
        return redirect(url_for("list_jobs"))

    email_values = request.form.get("candidate_email", "").strip()
    phone_values = request.form.get("candidate_phone", "").strip()
    try:
        score = max(0, min(100, float(request.form.get("score", 0))))
    except (TypeError, ValueError):
        score = 0

    application = JobApplication(
        job_id=job.id,
        resume_filename=request.form.get("resume_filename", "").strip(),
        candidate_email=email_values or None,
        candidate_phone=phone_values or None,
        score=score,
    )
    db.session.add(application)
    db.session.commit()
    flash(f"Application submitted for {job.title}.", "success")
    return redirect(url_for("list_jobs"))


@app.route("/analytics")
def analytics():
    job_count = JobPosting.query.count()
    application_count = JobApplication.query.count()
    top_jobs = (
        db.session.query(JobPosting.title, db.func.count(JobApplication.id))
        .join(JobApplication, JobApplication.job_id == JobPosting.id)
        .group_by(JobPosting.id)
        .order_by(db.func.count(JobApplication.id).desc())
        .limit(5)
        .all()
    )
    return render_template(
        "analytics.html",
        job_count=job_count,
        application_count=application_count,
        top_jobs=top_jobs,
    )

@app.route("/jobs/new", methods=["GET", "POST"])
def new_job():
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        description = request.form.get("description", "").strip()
        skills_required = request.form.get("skills_required", "").strip()
        experience_required = request.form.get("experience_required", "").strip()

        if not title or not description or not skills_required or not experience_required:
            flash("Please fill in all fields to create the job posting.", "error")
            return render_template(
                "job_form.html",
                title=title,
                description=description,
                skills_required=skills_required,
                experience_required=experience_required,
            )

        job = JobPosting(
            title=title,
            description=description,
            skills_required=skills_required,
            experience_required=experience_required,
        )
        db.session.add(job)
        db.session.commit()
        # invalidate cached job vectors after adding a new job
        invalidate_job_cache()
        flash("Job posting created successfully.", "success")
        return redirect(url_for("list_jobs"))

    return render_template("job_form.html")

@app.route("/test")
def test():
    return "TEST PAGE"

if __name__ == '__main__':
    port = int(os.getenv("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
