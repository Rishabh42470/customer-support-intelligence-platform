import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import streamlit as st
import pandas as pd
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.conversation import analyze_conversation, create_agent_summary
from src.priority import predict_ticket_priority

st.set_page_config(page_title="Support Intelligence AI", page_icon="🎧", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
[data-testid="stAppViewContainer"] {background:radial-gradient(circle at 80% 0%, #1e1b4b 0, #0b1020 38%, #080d18 100%); color:#eef2ff;}
[data-testid="stSidebar"] {background:#0b1222; border-right:1px solid #25314a;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif;}
.hero {padding:28px 30px;border:1px solid #334155;border-radius:20px;background:linear-gradient(120deg,rgba(37,99,235,.22),rgba(124,58,237,.18));margin-bottom:20px;}
.hero small {color:#a5b4fc;letter-spacing:2px;font-weight:700;}
.metric {padding:18px;border:1px solid #273449;border-radius:16px;background:rgba(15,23,42,.78);}
div[data-testid="stMetric"] {background:#111b2d;padding:14px;border:1px solid #273449;border-radius:14px;}
.stButton>button {border-radius:10px;border:1px solid #5264a2;}
.note {color:#aab7cf;font-size:.9rem;}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading intent model and sentence encoder (first run can take a few minutes)...")
def get_intent():
    from src.intent_classifier import IntentClassifier
    return IntentClassifier()
@st.cache_resource(show_spinner="Loading sentiment model from Hugging Face (first run can take a few minutes)...")
def get_sentiment():
    from src.sentiment import SentimentAnalyzer
    return SentimentAnalyzer()
@st.cache_resource(show_spinner="Building the FAQ embedding index...")
def get_rag():
    from src.rag import RAGAssistant
    return RAGAssistant()

def section_header(kicker, title, desc):
    st.markdown(f'<div class="hero"><small>{kicker.upper()}</small><h1>{title}</h1><div class="note">{desc}</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🎧 Support Intelligence")
    st.caption("AI-powered customer support workspace")
    page = st.radio("NAVIGATION", ["Overview", "Live Ticket Analyzer", "Intent Classification", "Sentiment Analysis", "Priority & Escalation", "RAG Knowledge Assistant", "Conversation Analytics", "Model Evaluation", "System Architecture", "About"], label_visibility="visible")
    st.divider()
    st.caption("Prototype · Banking77 · Synthetic FAQ data")

if page == "Overview":
    section_header("Customer operations · AI workspace", "Customer Support Intelligence", "A multi-module prototype that classifies customer intent, detects sentiment, prioritizes tickets, retrieves FAQ knowledge, and structures conversation handovers.")
    c1,c2,c3,c4=st.columns(4)
    for col,val,label in [(c1,"77","Banking77 intents"),(c2,"384","Embedding dimensions"),(c3,"5","FAQ documents"),(c4,"5","Integrated modules")]:
        with col: st.metric(label,val)
    st.subheader("Explore the platform")
    cards=[("01 · Intent","KNN semantic intent classification across 77 Banking77 categories."),("02 · Sentiment","RoBERTa-based positive, neutral, and negative sentiment."),("03 · Priority","Transparent rules for urgency and financial-security escalation."),("04 · RAG","FAISS similarity retrieval over a small fictional FAQ knowledge base."),("05 · Analytics","Rule-based extraction of issue, reference, actions, and unresolved items.")]
    cols=st.columns(2)
    for i,(title,desc) in enumerate(cards):
        with cols[i%2]:
            st.markdown(f"**{title}**  \n{desc}")
    st.info("Start with Live Ticket Analyzer to run the complete pipeline. The first run downloads model weights and requires internet access.")

elif page == "Live Ticket Analyzer":
    section_header("End-to-end workflow", "Live AI Ticket Analyzer", "Run all enabled modules on one customer message and inspect each decision.")
    message=st.text_area("Customer message", "I am extremely frustrated. My bank transfer has not arrived, and nobody is helping me.", height=120)
    if st.button("Analyze support request", type="primary", use_container_width=True):
        if not message.strip(): st.warning("Enter a message first.")
        else:
            try:
                from src.pipeline import analyze_support_request
                with st.spinner("Running intent, sentiment, priority, and FAQ retrieval..."):
                    result=analyze_support_request(message,get_intent(),get_sentiment(),get_rag())
                st.session_state["last_result"]=result
            except Exception as e: st.exception(e)
    result=st.session_state.get("last_result")
    if result:
        a,b,c,d=st.columns(4)
        a.metric("Intent",result["intent"]); b.metric("Sentiment",result["sentiment"]); c.metric("Priority",result["priority"]); d.metric("Routing",result["routing_status"])
        st.subheader("Decision details")
        st.write("**Escalation required:**", "Yes" if result["escalation_required"] else "No")
        st.write("**Priority reasons:**", ", ".join(result["priority_reasons"]))
        st.write("**Sentiment model score:**", result["sentiment_score"], "(model score; not a calibrated probability)")
        st.write("**Top intent neighbor-vote shares:**")
        st.dataframe(pd.DataFrame(result["top_3_predictions"]),use_container_width=True,hide_index=True)
        st.subheader("Knowledge-grounded support response")
        st.write(result["support_answer"])
        if result["knowledge_sources"]: st.dataframe(pd.DataFrame(result["knowledge_sources"]),use_container_width=True,hide_index=True)
        st.caption("RAG response is extractive: it displays retrieved FAQ text. It is not an LLM-generated answer.")

elif page == "Intent Classification":
    section_header("Module 01", "Intent Classification", "SentenceTransformer embeddings + distance-weighted KNN across all 77 Banking77 intents.")
    msg=st.text_area("Enter a customer message", "I lost my debit card and need to block it.",key="intent_msg")
    if st.button("Predict intent",type="primary"):
        try:
            out=get_intent().predict(msg); st.success(out["predicted_intent"]); st.write("Routing:",out["routing_status"]); st.write("Top-3 neighbor-vote shares (not calibrated probabilities)"); st.dataframe(pd.DataFrame(out["top_3_predictions"]),use_container_width=True,hide_index=True)
        except Exception as e: st.error(str(e))
    st.info("Model: all-MiniLM-L6-v2 (384 dimensions), KNN k=5, cosine distance, distance weighting. AUTO_ROUTE thresholds are prototype validation settings.")

elif page == "Sentiment Analysis":
    section_header("Module 02", "Customer Sentiment", "CardiffNLP RoBERTa sentiment baseline: negative, neutral, or positive.")
    msg=st.text_area("Enter a customer message", "I am very disappointed with the service.",key="sent_msg")
    if st.button("Analyze sentiment",type="primary"):
        try:
            out=get_sentiment().analyze(msg); st.metric("Detected sentiment",out["sentiment"]); st.metric("Model score",out["sentiment_score"]); st.bar_chart(pd.Series(out["all_scores"],name="Model score"))
        except Exception as e: st.error(str(e))
    st.warning("This model was pretrained on social-media text, not specifically banking support. The score is not calibrated and this module has only had sanity checks, not formal domain-specific evaluation.")

elif page == "Priority & Escalation":
    section_header("Module 03", "Ticket Priority & Escalation", "An explainable rule-based prototype—not a trained priority prediction model.")
    msg=st.text_area("Customer message", "I noticed an unauthorized cash withdrawal from my account.",key="priority_msg")
    if st.button("Evaluate priority",type="primary"):
        try:
            intent=get_intent().predict(msg); sentiment=get_sentiment().analyze(msg)
            cust={"customer_message":msg,"intent":intent["predicted_intent"],"sentiment":sentiment["sentiment"],"routing_status":intent["routing_status"]}
            out=predict_ticket_priority(cust); st.metric("Priority",out["priority"]); st.write("Intent:",cust["intent"]); st.write("Sentiment:",cust["sentiment"]); st.write("Routing:",cust["routing_status"]); st.write("Ticket status:",out["ticket_status"]); st.write("Escalation:",out["escalation_required"]); st.write("Reasons:",out["priority_reasons"])
        except Exception as e: st.error(str(e))
    st.caption("The prototype's resolved-keyword rule may mark a ticket resolved from wording alone. A production workflow should require explicit confirmation.")

elif page == "RAG Knowledge Assistant":
    section_header("Module 04", "RAG Knowledge Assistant", "Retrieve relevant FAQ passages using normalized MiniLM embeddings and FAISS inner-product similarity.")
    q=st.text_area("Ask a support question", "My bank transfer has not arrived. What should I check?",key="rag_q")
    if st.button("Search knowledge base",type="primary"):
        try:
            out=get_rag().answer(q); st.subheader("Retrieved response"); st.write(out["answer"])
            if out["sources"]: st.subheader("Sources"); st.dataframe(pd.DataFrame(out["sources"]),use_container_width=True,hide_index=True)
            else: st.info("No FAQ passed the similarity threshold. This knowledge base may not cover the question.")
        except Exception as e: st.error(str(e))
    st.warning("The five FAQs are fictional demonstration content, not official bank policy. The answer is extractive, not generated by FLAN-T5. Similarity threshold 0.48 is provisional and based on a small demo.")

elif page == "Conversation Analytics":
    section_header("Module 05", "Conversation Analytics", "Extract a structured handover from a customer-agent transcript using transparent rules.")
    sample="""Customer: My debit card payment failed, but money was deducted from my bank account.
Agent: I am sorry for the inconvenience. Could you please share your transaction reference?
Customer: Yes, my transaction reference is TXN12345.
Agent: Thank you. We have registered your complaint and forwarded it to the payments team.
Customer: When will I get my money back?
Agent: The payments team needs to investigate the transaction.
Customer: Okay, but please resolve it as soon as possible."""
    transcript=st.text_area("Conversation transcript",sample,height=260)
    if st.button("Analyze conversation",type="primary"):
        if transcript.strip():
            out=analyze_conversation(transcript)
            for k,v in out.items(): st.write(f"**{k.replace('_',' ').title()}:**",v)
            st.subheader("Agent handover"); st.code(create_agent_summary(out))
        else: st.warning("Paste a conversation first.")
    st.caption("Prototype keyword extraction; test on varied transcripts before using operationally. It does not perform robust abstractive summarization.")

elif page == "Model Evaluation":
    section_header("Evaluation", "Model Performance", "Recorded results from the notebook experiments. Metrics are shown with their evaluation context.")
    st.subheader("Intent classification — Banking77")
    x,y=st.columns(2); x.metric("BERT Tiny test accuracy","86.07%"); y.metric("BERT Tiny test macro F1","0.8565")
    x,y=st.columns(2); x.metric("KNN validation accuracy","91.21%"); y.metric("KNN validation macro F1","0.9125")
    st.caption("KNN values are validation metrics (validation size 1,501); BERT values are test metrics. They are different splits and should not be compared as a strict apples-to-apples benchmark. Notebook reported KNN test accuracy rounded to approximately 92%.")
    st.subheader("Routing threshold trade-off (validation)")
    df=pd.DataFrame([{"Score threshold":"0.50","Margin":"0.15","Auto-route coverage":"95.60%","Auto-route accuracy":"93.66%","Human review":"4.40%"},{"Score threshold":"0.60","Margin":"0.20","Auto-route coverage":"93.00%","Auto-route accuracy":"94.56%","Human review":"7.00%"},{"Score threshold":"0.70","Margin":"0.25","Auto-route coverage":"87.48%","Auto-route accuracy":"96.34%","Human review":"12.52%"},{"Score threshold":"0.80","Margin":"0.30","Auto-route coverage":"83.54%","Auto-route accuracy":"97.37%","Human review":"16.46%"}])
    st.dataframe(df,use_container_width=True,hide_index=True)
    st.subheader("BERT model artifact"); st.write("Saved file: `models/customer_support_bert.keras` (approximately 51 MB). It is included for the baseline experiment; this app does not automatically load it during startup.")
    st.info("Sentiment has sanity-check examples only. Priority and conversation analytics are rule-based. RAG threshold is provisional. No formal accuracy metrics are claimed for those modules.")

elif page == "System Architecture":
    section_header("Technical overview", "System Architecture", "A modular pipeline with lazy-loaded models and a rebuilt in-memory FAISS index.")
    st.code("""Customer message\n   ├── MiniLM embeddings → KNN intent (77 classes) → routing status\n   ├── CardiffNLP RoBERTa → sentiment\n   ├── Rules → ticket priority / escalation\n   └── MiniLM embeddings → FAISS FAQ retrieval → extractive response\n                 ↓\n          Unified ticket analysis\n\nConversation transcript → rule-based structured handover""",language="text")
    st.write("**Runtime:** Streamlit · Python · scikit-learn · Sentence Transformers · Transformers · FAISS · TensorFlow/Keras artifact (baseline)")
    st.write("**Startup behavior:** KNN/encoder, sentiment model, and FAQ index load only when their module is first used. First use requires internet access to fetch Hugging Face weights.")

else:
    section_header("Project information", "About This Project", "AI-powered customer support intelligence portfolio prototype.")
    st.markdown("""**Built with:** TensorFlow/Keras BERT Tiny baseline, Sentence Transformers, KNN, CardiffNLP RoBERTa, FAISS, Streamlit, Python.\n\n**Dataset:** Banking77 for intent classification.\n\n**Purpose:** Demonstrate an integrated customer-support workflow from message understanding to agent handover.""")
    st.warning("This is an educational prototype, not a real banking service. Do not enter real account numbers, passwords, OTPs, card details, or other sensitive information. The included FAQ content is fictional and must not be treated as financial advice or official bank policy.")
