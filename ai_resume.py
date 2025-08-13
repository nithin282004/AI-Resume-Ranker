
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import fitz  # PyMuPDF
import spacy

# Load models once
@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-mpnet-base-v2')

@st.cache_resource
def load_spacy_model():
    return spacy.load("en_core_web_sm")

model = load_model()
nlp = load_spacy_model()

# Extract and clean PDF text
def extract_text_from_pdf(file):
    text = ""
    with fitz.open(stream=file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

#     return sorted(missing_keywords)
def extract_clean_lemmas(text):
    doc = nlp(text.lower())
    return {
        token.lemma_ for token in doc
        if token.is_alpha                      # Keep only words
        and len(token.text) > 2                # Avoid tiny tokens like "ai", "ml"
        and not token.is_stop                  # Remove stopwords
        and token.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}  # Keep only content-bearing words
    }

def get_missing_keywords(jd_text, resume_text):
    jd_lemmas = extract_clean_lemmas(jd_text)
    resume_lemmas = extract_clean_lemmas(resume_text)
    missing_keywords = jd_lemmas - resume_lemmas
    return sorted(missing_keywords)


# Streamlit UI
st.title("📄 AI Resume Ranker using BERT + NLP")
st.markdown("Upload multiple resumes and paste the job description to rank them by relevance and keyword match.")

uploaded_files = st.file_uploader("📤 Upload Resumes (PDF)", type="pdf", accept_multiple_files=True)
jd_input = st.text_area("📝 Paste Job Description Here")

if st.button("🔍 Rank Resumes"):
    if not uploaded_files or not jd_input.strip():
        st.warning("Please upload at least one resume and enter a job description.")
    else:
        with st.spinner("Processing..."):
            jd_embedding = model.encode([jd_input])
            jd_lemmas = extract_clean_lemmas(jd_input)

            results = []

            for file in uploaded_files:
                resume_text = extract_text_from_pdf(file)
                resume_embedding = model.encode([resume_text])
                similarity = cosine_similarity(jd_embedding, resume_embedding).flatten()[0]

                missing_keywords = get_missing_keywords(jd_input, resume_text)

                results.append({
                    "name": file.name,
                    "similarity": similarity,
                    "missing_keywords": missing_keywords
                })

            # Sort by similarity
            results.sort(key=lambda x: x["similarity"], reverse=True)

            st.subheader("📊 Ranked Resumes:")
            for res in results:
                st.markdown("---")
                st.subheader(f"✅ **{res['name']}** — `{round(res['similarity'] * 100, 2)}% match`")

                if res["missing_keywords"]:
                    st.warning("⚠️ **Missing Keywords:**")
                    cols = st.columns(4)
                    for i, keyword in enumerate(res["missing_keywords"]):
                        cols[i % 4].markdown(f"- `{keyword}`")
                else:
                    st.success("✅ No important keywords missing from this resume.")

           