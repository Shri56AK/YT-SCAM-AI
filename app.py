import os
import pandas as pd
import streamlit as st
from src.predict import SpamPredictor
from src.youtube import fetch_video_comments

st.set_page_config(page_title="YT-SCAM AI", page_icon="🛡️", layout="wide")
st.title("🛡️ YT-SCAM AI")
st.caption("Spam classification plus rule-based scam-risk and creator-promotion triage. Human review is used for uncertain cases.")

@st.cache_resource
def load_predictor():
    return SpamPredictor()

try:
    predictor = load_predictor()
except FileNotFoundError:
    st.error("Trained model not found. Add your CSV and run `python -m src.train` first.")
    st.stop()

single_tab, video_tab, metrics_tab = st.tabs(["Comment analyser", "Analyse a YouTube video", "Model evaluation"])

with single_tab:
    st.subheader("Analyse an individual comment")
    comment = st.text_area("Comment text", height=130, placeholder="Paste a YouTube comment...")
    author = st.text_input("Author (optional)")
    video_name = st.text_input("Video name (optional)")
    if st.button("Analyse comment", type="primary", disabled=not comment.strip()):
        result = predictor.predict(comment, author, video_name)
        if result["label"] == "manual_review":
            st.warning("Manual review required")
            for reason in result.get("review_reasons", []):
                st.write(f"- {reason}")
        elif result["label"] == "spam":
            st.error("Potential spam detected")
        else:
            st.success("Not classified as spam")
        st.metric("Estimated spam probability", f"{result['spam_probability']:.1%}")
        st.caption(f"ML classification: {result['ml_label']} | Final decision: {result['decision']}")
        st.info(result["disclaimer"])
        explanation = predictor.explain(comment, author, video_name)
        if explanation.get("available") and explanation.get("terms"):
            st.write("Influential terms (positive scores lean toward spam):")
            st.dataframe(pd.DataFrame(explanation["terms"]), width="stretch")
        st.session_state.setdefault("history", []).insert(0, {
            "comment": comment[:180], "prediction": result["label"],
            "ml_prediction": result["ml_label"],
            "spam_probability": result["spam_probability"],
            "review_reasons": "; ".join(result.get("review_reasons", []))
        })

    if st.session_state.get("history"):
        st.subheader("Session prediction history")
        st.dataframe(pd.DataFrame(st.session_state["history"]), width="stretch")

with video_tab:
    st.subheader("Fetch and classify public comments")
    st.caption("Requires a YouTube Data API v3 key. The key is read from the YOUTUBE_API_KEY environment variable.")
    video_id = st.text_input("YouTube video ID")
    limit = st.slider("Maximum comments to fetch", 10, 100, 50, 10)
    if st.button("Fetch and analyse comments", disabled=not video_id.strip()):
        api_key = os.getenv("YOUTUBE_API_KEY")
        try:
            comments = fetch_video_comments(video_id.strip(), api_key, limit)
            if not comments:
                st.warning("No public top-level comments were returned.")
            else:
                rows = []
                for item in comments:
                    result = predictor.predict(item["content"], item["author"], "")
                    rows.append({**item, "prediction": result["label"],
                                 "ml_prediction": result["ml_label"],
                                 "spam_probability": result["spam_probability"],
                                 "review_reasons": "; ".join(result.get("review_reasons", []))})
                result_df = pd.DataFrame(rows)
                st.dataframe(result_df, width="stretch")
                c1, c2, c3 = st.columns(3)
                c1.metric("Spam", int((result_df["prediction"] == "spam").sum()))
                c2.metric("Manual review", int((result_df["prediction"] == "manual_review").sum()))
                c3.metric("Not spam", int((result_df["prediction"] == "not_spam").sum()))
                st.download_button("Download analysis CSV",
                    result_df.to_csv(index=False).encode("utf-8"),
                    file_name="youtube_comment_analysis.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not fetch comments: {exc}")

with metrics_tab:
    st.subheader("Held-out test evaluation")
    metrics_path = "reports/evaluation.json"
    if os.path.exists(metrics_path):
        import json
        metrics = json.load(open(metrics_path, encoding="utf-8"))
        cols = st.columns(4)
        for col, key in zip(cols, ["accuracy", "precision", "recall", "f1"]):
            col.metric(key.title(), f"{metrics['test_metrics'][key]:.3f}")
        st.write(f"Selected model: **{metrics['selected_model']}**")
        st.write(f"Mean stratified CV F1: **{metrics['best_cross_validation_f1']:.3f}**")
        if os.path.exists("reports/confusion_matrix.png"):
            st.image("reports/confusion_matrix.png", caption="Confusion matrix")
        if os.path.exists("reports/cv_results.csv"):
            st.write("Cross-validation model comparison")
            st.dataframe(pd.read_csv("reports/cv_results.csv"), width="stretch")
    else:
        st.info("Evaluation report not found. Train the model first.")

st.divider()
st.caption("Educational decision-support tool. The source dataset has binary spam labels; scam-related phrases and creator promotion are routed by transparent rules to manual review, not treated as a separately trained scam class. A not-spam result does not establish that a URL is safe.")
