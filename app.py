# import packages
import streamlit as st
import pandas as pd
import re
import os
from pathlib import Path
from collections import Counter

# ---------------- Helper: paths ----------------
def get_dataset_path():
    # data/customer_reviews.csv located beside app.py
    current_dir = Path(__file__).resolve().parent
    csv_path = current_dir / "data" / "customer_reviews.csv"
    return csv_path

# ---------------- Helper: cleaning ----------------
def clean_text(text):
    text = str(text)
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)  # remove punctuation
    text = re.sub(r"\s+", " ", text)     # normalize spaces
    return text

# ---------------- Helper: very simple sentiment ----------------
# Score = (#pos - #neg) / max(1, #words); purely for demo (no external libs)
_POS = {
    "good","great","excellent","amazing","awesome","love","fast","solid",
    "best","perfect","nice","happy","satisfied","recommend","fantastic",
    "cool","bright","smooth","reliable","durable","affordable","value","long","strong"
}
_NEG = {
    "bad","poor","terrible","awful","hate","slow","lag","worst","buggy","broken",
    "expensive","noisy","hot","overheat","overheats","issue","problem","crash",
    "disappoint","disappointed","weak","short","drain","drains","pricey"
}

def simple_sentiment_score(text: str) -> float:
    toks = clean_text(text).split()
    if not toks:
        return 0.0
    pos = sum(1 for t in toks if t in _POS)
    neg = sum(1 for t in toks if t in _NEG)
    return (pos - neg) / max(1, len(toks))

# ---------------- UI ----------------
st.title("Hello, GenAI!")
st.write("This is your GenAI-powered data processing app.")

# Layout buttons side-by-side
col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("📥 Ingest Dataset"):
        try:
            csv_path = get_dataset_path()
            st.session_state["df"] = pd.read_csv(csv_path)
            st.success(f"Dataset loaded from {csv_path}")
        except FileNotFoundError:
            st.error("Dataset not found. Please check the file path or upload below.")

with col2:
    uploaded = st.file_uploader("Or upload CSV", type=["csv"], key="uploader")
    if uploaded is not None:
        try:
            st.session_state["df"] = pd.read_csv(uploaded)
            st.success(f"Uploaded {len(st.session_state['df'])} rows.")
        except Exception as e:
            st.error(f"Upload failed: {e}")

with col3:
    if st.button("🧹 Parse Reviews"):
        if "df" in st.session_state:
            if "SUMMARY" not in st.session_state["df"].columns:
                st.error("Column 'SUMMARY' not found in dataset.")
            else:
                st.session_state["df"]["CLEANED_SUMMARY"] = st.session_state["df"]["SUMMARY"].apply(clean_text)
                st.success("Reviews parsed and cleaned → column 'CLEANED_SUMMARY'.")
        else:
            st.warning("Please ingest or upload a dataset first.")

with col4:
    if st.button("💾 Save (cleaned) CSV"):
        if "df" in st.session_state:
            out_path = Path(__file__).resolve().parent / "data" / "customer_reviews_cleaned.csv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            st.session_state["df"].to_csv(out_path, index=False)
            st.success(f"Saved to {out_path}")
        else:
            st.warning("No data to save yet.")

st.divider()

# Display & analyze if data exists
if "df" in st.session_state:
    df = st.session_state["df"]

    # Ensure required columns exist
    needed_cols = {"PRODUCT", "SUMMARY"}
    missing = needed_cols - set(df.columns)
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        st.stop()

    # Compute SENTIMENT_SCORE if missing
    if "SENTIMENT_SCORE" not in df.columns:
        df["SENTIMENT_SCORE"] = df["SUMMARY"].apply(simple_sentiment_score)
        st.info("Computed simple SENTIMENT_SCORE (demo lexicon).")

    # KPIs
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Total Reviews", len(df))
    with c2:
        st.metric("Unique Products", df["PRODUCT"].nunique())
    with c3:
        st.metric("Avg Sentiment (all)", f"{df['SENTIMENT_SCORE'].mean():.3f}")

    st.subheader("🔍 Filter by Product")
    product = st.selectbox("Choose a product", ["All Products"] + sorted(df["PRODUCT"].dropna().unique().tolist()))
    st.subheader(f"📁 Reviews for {product}")

    filtered_df = df if product == "All Products" else df[df["PRODUCT"] == product]
    st.dataframe(filtered_df, use_container_width=True)

    st.subheader("📈 Sentiment Score by Product (mean)")
    grouped = df.groupby("PRODUCT", dropna=True)["SENTIMENT_SCORE"].mean().sort_values(ascending=False)
    if len(grouped) > 0:
        st.bar_chart(grouped)
    else:
        st.info("No sentiment data available to chart.")

    # ---------- Keyword frequency on filtered set ----------
    st.subheader("🔤 Top Keywords (Filtered Reviews)")
    # Use CLEANED_SUMMARY if available, else SUMMARY
    source_col = "CLEANED_SUMMARY" if "CLEANED_SUMMARY" in filtered_df.columns else "SUMMARY"
    text_blob = " ".join(map(str, filtered_df[source_col].fillna("")))
    tokens = clean_text(text_blob).split()

    # simple stopwords
    stop = {
        "the","a","an","and","or","to","is","are","was","were","of","in","on","for","with","it","this","that",
        "i","you","we","they","he","she","as","at","by","from","be","have","has","had","but","not","so","if",
        "my","our","your","their","its","very","more","most","can","could","would","should","will","just",
    }
    terms = [t for t in tokens if t and t not in stop and not t.isdigit()]
    counts = Counter(terms).most_common(20)
    if counts:
        kw_df = pd.DataFrame(counts, columns=["term","count"])
        st.dataframe(kw_df, use_container_width=True)
        st.bar_chart(kw_df.set_index("term"))
    else:
        st.info("No keywords to display (after cleaning/stopword removal).")

    st.divider()

    # ---------- Optional: insert a new review ----------
    st.subheader("➕ Insert a new review")
    with st.form("insert_form"):
        colA, colB = st.columns([1,2])
        with colA:
            new_product = st.text_input("PRODUCT", placeholder="e.g., Phone A")
        with colB:
            new_summary = st.text_input("SUMMARY", placeholder="e.g., Battery lasts two days")
        add_row = st.form_submit_button("Insert Row")
    if add_row:
        if not new_product.strip() or not new_summary.strip():
            st.warning("Please provide both PRODUCT and SUMMARY.")
        else:
            new_row = pd.DataFrame([{
                "PRODUCT": new_product.strip(),
                "SUMMARY": new_summary.strip(),
                # auto-compute sentiment for the new row
                "SENTIMENT_SCORE": simple_sentiment_score(new_summary.strip())
            }])
            st.session_state["df"] = pd.concat([st.session_state["df"], new_row], ignore_index=True)
            st.success("Row inserted and sentiment computed.")

else:
    st.info("No data loaded yet. Click **Ingest Dataset** or upload a CSV.")
