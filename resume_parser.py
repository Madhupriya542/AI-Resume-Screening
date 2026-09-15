import pdfplumber
import re
from collections import Counter


def _read_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def _find_emails(text):
    return re.findall(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', text)


def _find_phones(text):
    phones = re.findall(r'\+?\d[\d\s\-()]{7,}\d', text)
    # normalize phones
    norm = []
    for p in phones:
        cleaned = re.sub(r'[^0-9+]', '', p)
        if 7 <= len(cleaned.replace('+', '')) <= 15:
            norm.append(cleaned)
    return list(dict.fromkeys(norm))


def _extract_skills(text):
    skills_list = [
        'python', 'flask', 'django', 'sql', 'postgresql', 'mysql', 'mongodb',
        'java', 'javascript', 'react', 'angular', 'nodejs', 'node', 'html', 'css',
        'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'sklearn',
        'ai', 'nlp', 'natural language processing', 'git', 'docker', 'kubernetes',
        'aws', 'azure', 'gcp', 'rest', 'graphql', 'excel', 'pandas', 'numpy',
        'r', 'matlab', 'c++', 'c#'
    ]
    text_lower = text.lower()
    found = []
    for skill in skills_list:
        # match whole words or common multi-word tokens
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(set(found), key=lambda s: found.index(s))


def _extract_education(text):
    education_keywords = [
        'b.tech', 'b.e', 'm.tech', 'mca', 'bca', 'bachelor', 'master', 'phd', 'bs', 'ms'
    ]
    text_lower = text.lower()
    found = []
    for edu in education_keywords:
        # Use word boundaries to match whole words only
        pattern = r'\b' + re.escape(edu) + r'\b'
        if re.search(pattern, text_lower):
            found.append(edu.upper())
    return sorted(set(found), key=lambda s: found.index(s))


def _extract_experience_years(text):
    # Find patterns like '3 years', '5+ years', '2015-2019' etc.
    years = []
    m = re.findall(r'(\d{1,2})\s*\+?\s*(?:years|yrs)\b', text.lower())
    for val in m:
        try:
            years.append(int(val))
        except ValueError:
            continue
    return sorted(set(years))


def _top_keywords(text, n=8):
    # simple frequency-based keyword extraction
    words = re.findall(r"[a-zA-Z]{2,}", text.lower())
    stop = set([
        'the', 'and', 'for', 'with', 'that', 'this', 'from', 'have', 'has', 'are',
        'was', 'were', 'will', 'can', 'but', 'not', 'or', 'on', 'in', 'to', 'of',
        'a', 'an', 'by', 'as', 'at', 'be', 'is'
    ])
    filtered = [w for w in words if w not in stop and len(w) > 2]
    counts = Counter(filtered)
    return [w for w, _ in counts.most_common(n)]


def extract_resume_data(pdf_path):
    text = _read_text_from_pdf(pdf_path)

    email = _find_emails(text)
    phone = _find_phones(text)
    skills = _extract_skills(text)
    education = _extract_education(text)
    experience_years = _extract_experience_years(text)
    keywords = _top_keywords(text, n=10)

    summary = text.strip().replace('\n', ' ')[:1000]

    return {
        'text': text,
        'summary': summary,
        'email': email,
        'phone': phone,
        'skills': skills,
        'education': education,
        'experience_years': experience_years,
        'keywords': keywords,
    }