import streamlit as st
import os
from dotenv import load_dotenv
from openai import AzureOpenAI
from pdf2image import convert_from_path
import pytesseract
import PyPDF2
from pathlib import Path
import re

# Load environment variables
load_dotenv()

# Validate secrets
required_keys = ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"]
for key in required_keys:
    if not os.getenv(key):
        st.error(f"❌ Missing {key} in .env")
        st.stop()

# Initialize Azure OpenAI client
client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-01"
)
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")

# Paths
ASSETS_DIR = Path("assets")
GUIDELINE_PDF = ASSETS_DIR / "guidelines.pdf"

# --- Helper: Clean OCR text ---
def clean_ocr_text(text):
    # Remove excessive whitespace while preserving paragraph breaks
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = re.sub(r'[^\x20-\x7E\n\t]', '', text)  # Keep printable ASCII + newlines
    return text.strip()

# --- OCR guideline PDF (cached) ---
# --- OCR guideline PDF (cached) ---
@st.cache_resource
def extract_guideline_text():
    if not GUIDELINE_PDF.exists():
        st.error("❌ Missing ./assets/guidelines.pdf")
        st.stop()
    
    st.info("🖼️ Exctracting data from guideline PDF...")
    
    try:
        images = convert_from_path(str(GUIDELINE_PDF))
    except Exception as e:
        st.error(f"Poppler error: {e}")
        st.stop()
    
    # Create a single progress bar and status text
    progress_bar = st.progress(0)
    status_text = st.empty()
    text = ""

    for i, img in enumerate(images):
        status_text.text(f"Processing Page {i+1}/{len(images)}...")
        text += pytesseract.image_to_string(img)
        progress_bar.progress((i + 1) / len(images))
    
    status_text.text("✅ Guidlines Reading Complete.")
    cleaned = clean_ocr_text(text)
    st.success("✅ Guidelines extracted and cleaned.")
    return cleaned

# --- Extract full user PDF text ---
def extract_full_user_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + "\n"
    return text

# --- Streamlit App ---
st.set_page_config(page_title="Guideline Compliance Checker", layout="wide")
st.title("Automatic Guideline Compliance Checker")

# Load guideline
guideline_text = extract_guideline_text()

# Upload user PDF
uploaded = st.file_uploader("📤 Upload your PDF (e.g., 657-page document)", type="pdf")

if uploaded:
    with st.spinner("📄 Extracting full text from your PDF..."):
        user_text = extract_full_user_pdf(uploaded)
    
    # --- Step 1: Extract requirements from guideline ---
    st.info("🧠 Extracting key requirements from guideline...")
    
    # Use more of the guideline (up to 100k chars if possible)
    guideline_input = guideline_text[:100000] if len(guideline_text) > 12000 else guideline_text

    req_prompt = f"""
You are a policy compliance expert. Extract a clean list of all mandatory, actionable requirements from the following official guideline.

Rules:
- ONLY include requirements that use words like: shall, must, required, mandatory, should (if enforceable).
- Each requirement must be a complete sentence.
- Ignore: tables, figures, examples, definitions, background, contact info.
- Format: one requirement per line, prefix with "- ".

Guideline:
{guideline_input}
"""

    try:
        req_response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[{"role": "user", "content": req_prompt}],
            temperature=0,
            max_tokens=1200
        )
        raw_output = req_response.choices[0].message.content.strip()
        
        # Parse requirements
        requirements = []
        for line in raw_output.split("\n"):
            line = line.strip()
            if line.startswith("- "):
                req = line[2:].strip()
                if req:
                    requirements.append(req)
        
        if not requirements:
            st.warning("⚠️ No requirements extracted. Showing raw guideline excerpt for debugging:")
            st.text_area("Guideline (first 2000 chars)", guideline_input[:2000], height=200)
            st.stop()
        
        st.success(f"✅ Extracted {len(requirements)} requirements.")
    
    except Exception as e:
        st.error(f"❌ Failed to extract requirements: {str(e)}")
        st.stop()

    # --- Step 2: Audit each requirement against full user PDF ---
    st.info("🔍 Checking each requirement against your document...")
    findings = []
    progress = st.progress(0)

    # Use full user text (or large sample)
    user_input = user_text[:150000] if len(user_text) > 150000 else user_text

    for i, req in enumerate(requirements):
        audit_prompt = f"""
You are a strict compliance auditor. Determine if the following requirement is **satisfied** in the submitted document.

Requirement: "{req}"

Submitted Document:
{user_input}

Answer ONLY one of:
✅ SATISFIED
❌ NOT SATISFIED
"""

        try:
            audit_response = client.chat.completions.create(
                model=DEPLOYMENT,
                messages=[{"role": "user", "content": audit_prompt}],
                temperature=0,
                max_tokens=10
            )
            status = audit_response.choices[0].message.content.strip()
            findings.append({"requirement": req, "status": status})
        except Exception:
            findings.append({"requirement": req, "status": "⚠️ ERROR"})
        
        progress.progress((i + 1) / len(requirements))

    # --- Final Output ---
    st.subheader("📋 Compliance Findings")

    satisfied = 0
    for f in findings:
        if "✅ SATISFIED" in f["status"]:
            st.success(f"**{f['requirement']}**")
            satisfied += 1
        elif "❌ NOT SATISFIED" in f["status"]:
            st.error(f"**{f['requirement']}**")
        else:
            st.warning(f"**{f['requirement']}** (Review manually)")

    st.metric("Requirements Met", f"{satisfied}/{len(findings)}")

    st.caption("Guidelines verification Completed")