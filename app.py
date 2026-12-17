"""Entry point.  python -m streamlit run app.py
Two separate pages: 'Check a message' (plain language, for ordinary users) and 'Researcher view' (benchmark and technical detail).
For a public deployment, hide the researcher page:  set HIDE_RESEARCHER_VIEW=1"""
import os
import streamlit as st

st.set_page_config(page_title="Scam Message Checker (prototype)", page_icon="🔍", layout="wide")
pages = [st.Page("user_page.py", title="Check a message", icon="🔍", default=True)]
if os.environ.get("HIDE_RESEARCHER_VIEW", "0") != "1":
    pages.append(st.Page("researcher_page.py", title="Researcher view", icon="📊"))
st.navigation(pages).run()
