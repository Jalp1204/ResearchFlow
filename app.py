import streamlit as st
from ui.sidebar import render_sidebar
from ui.upload import render_upload_page
from ui.discover import render_discover_section
from ui.chat import render_chat_page
from ui.translate import render_translate_page

st.set_page_config(
    page_title="ResearchFlow",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "processed_papers" not in st.session_state:
    st.session_state.processed_papers = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

settings = render_sidebar()
st.markdown("""
<style>
.block-container {padding-top:3.8rem; max-width:1180px}
.rf-hero {border-radius:18px; padding:1.6rem 2rem; margin-bottom:1rem;
 color:#f6fffc; background:radial-gradient(circle at 96% 120%,#15786b,transparent 48%),#10263b}
.rf-hero small {letter-spacing:.17em;color:#88e6cf;font-weight:650}
.rf-hero h1 {font-size:clamp(2rem,5vw,3.2rem);color:white;padding:.2em 0;letter-spacing:-.045em}
.rf-hero p {margin:0;color:#d6eeeb}
[data-testid="stMetric"] {border:1px solid #8392a344;padding:.6rem 1rem;border-radius:12px}
</style>
<section class="rf-hero">
<small>RESEARCH WORKSPACE</small>
<h1>ResearchFlow</h1>
<p>Find a paper, ask questions and check the passages behind each answer.</p>
</section>
""", unsafe_allow_html=True)
st.caption("Groq processes text for answers and translations. Use public documents.")
tab1, discover, tab2, tab3 = st.tabs(["Library", "Discover", "Chat", "Translate"])

with discover:
    render_discover_section()

with tab1:
    render_upload_page(settings)

with tab2:
    render_chat_page(settings)

with tab3:
    render_translate_page(settings)