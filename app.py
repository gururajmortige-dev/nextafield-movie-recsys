import streamlit as st
import requests

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="Movie RecSys Dashboard", page_icon="🎬", layout="wide")

st.title("🎬 Hybrid Movie Recommendation Engine")
st.caption("Next Afield Technologies AI/ML Internship · Powered by FastAPI + FAISS + Two-Tower NCF")

# Sidebar controls
st.sidebar.header("⚙️ Recommendation Settings")
user_id = st.sidebar.number_input("User ID (0 - 942)", min_value=0, max_value=942, value=0, step=1)
top_k = st.sidebar.slider("Number of Recommendations (top_k)", min_value=1, max_value=20, value=10)
get_recs = st.sidebar.button("Get Recommendations", type="primary", use_container_width=True)

# Check API health
try:
    health = requests.get(f"{API_BASE}/health", timeout=2)
    if health.status_code == 200:
        st.sidebar.success("FastAPI Backend: Online")
    else:
        st.sidebar.warning("FastAPI Backend: Issue detected")
except Exception:
    st.sidebar.error("FastAPI Backend: Offline (Run uvicorn first!)")

# Main tabs
tab1, tab2 = st.tabs(["🍿 Recommendations", "📊 Model Metrics"])

with tab1:
    st.subheader(f"Top {top_k} Movies for User #{user_id}")
    if get_recs or "recs_loaded" not in st.session_state:
        try:
            resp = requests.get(f"{API_BASE}/recommend/{user_id}", params={"top_k": top_k}, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                st.session_state["recs_loaded"] = True
                recs = data.get("recommendations", data) if isinstance(data, dict) else data

                if isinstance(recs, list) and len(recs) > 0:
                    for idx, item in enumerate(recs, start=1):
                        title = item.get("title", item.get("movie_title", f"Movie #{item.get('movie_id', idx)}"))
                        score = item.get("score", item.get("similarity", "N/A"))
                        genres = item.get("genres", item.get("genre", ""))

                        with st.container(border=True):
                            col1, col2 = st.columns([4, 1])
                            with col1:
                                st.markdown(f"**{idx}. {title}**")
                                if genres:
                                    st.caption(f"Genres: {genres}")
                            with col2:
                                if isinstance(score, (int, float)):
                                    st.metric("Score", f"{score:.4f}")
                                else:
                                    st.metric("Score", str(score))
                else:
                    st.json(data)
            else:
                st.error(f"API Error {resp.status_code}: {resp.text}")
        except Exception as e:
            st.error("Backend server band aahe! Terminal 1 madhe `uvicorn src.api:app --reload --port 8000` chalu kar.")
            st.code(str(e))

with tab2:
    st.subheader("Pipeline & Evaluation Metrics")
    try:
        m_resp = requests.get(f"{API_BASE}/metrics", timeout=5)
        if m_resp.status_code == 200:
            st.json(m_resp.json())
        else:
            st.warning(f"Could not fetch metrics: {m_resp.status_code}")
    except Exception:
        st.info("FastAPI server chalu kelyavar metrics ithe distil.")