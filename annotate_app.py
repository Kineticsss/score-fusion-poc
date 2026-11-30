"""Labeling app.  python -m streamlit run annotate_app.py
Each annotator runs this on their own machine/copy and only sees message text (source labels are hidden).
Labels save to annotations/<task>__<annotator>.csv after every message, so you can stop and resume."""
import os, time
import pandas as pd, streamlit as st
from annotation_tools import LABELS, LANGS, TASKS, ann_path, read_ann, task_sheet

st.set_page_config(page_title="Message labeling", layout="centered")
ADIR, RES = "annotations", "results"
os.makedirs(ADIR, exist_ok=True)
st.title("Message labeling")
who = st.sidebar.selectbox("You are", ["annotator1", "annotator2", "adjudicator"])
task = st.sidebar.selectbox("Task", TASKS, help="pilot = guide check; language = language labels; B2-B6 = work queue batches")
is_lang = task == "language"
opts = LANGS if is_lang else LABELS

if who == "adjudicator":
    dpath = f"{RES}/annotation_{task}_disagreements.csv"
    if not os.path.exists(dpath):
        st.info(f"Run: python annotation_tools.py kappa --task {task}  to create the disagreement list."); st.stop()
    sheet = pd.read_csv(dpath, keep_default_na=False)
else:
    sheet = task_sheet(task, RES)
done = read_ann(ADIR, task, who); saved = dict(zip(done.uid, done.label))
todo = [u for u in sheet.uid if u not in saved]
st.sidebar.metric("Done", f"{len(saved)} / {len(sheet)}")
st.sidebar.progress(len(saved) / max(len(sheet), 1))
if not todo:
    st.success("All messages in this task are labeled. Thank you."); st.stop()

uid = todo[0]; row = sheet[sheet.uid == uid].iloc[0]
st.caption(f"{uid}")
st.markdown(f"> {row.text_shareable}")
if who == "adjudicator":
    st.warning(f"annotator1: **{row.label_annotator1}**   |   annotator2: **{row.label_annotator2}**")
if not is_lang:
    with st.expander("Label definitions (short)"):
        st.markdown("- **scam**: tries to deceive the recipient into giving money, personal/account information, or taking a harmful action.\n"
                    "- **legitimate**: genuine message that does not try to deceive (personal chat, transactional/service notice, official advisory, scam warning).\n"
                    "- **nondeceptive_promotion**: ordinary advertising from an identifiable business with no false claims.\n"
                    "- **insufficient_evidence**: too short, cut off, or unclear to judge.")
choice = st.radio("Label" if not is_lang else "Language of this message", opts, index=None, key=f"r_{who}_{task}_{uid}")
border = st.checkbox("Borderline (flag for discussion)", key=f"b_{who}_{task}_{uid}")
note = st.text_input("Note (optional)", key=f"n_{who}_{task}_{uid}")
if st.button("Save and next", type="primary", disabled=choice is None):
    new = pd.concat([done, pd.DataFrame([dict(uid=uid, label=choice, borderline=border, note=note, timestamp=int(time.time()))])])
    new.to_csv(ann_path(ADIR, task, who), index=False); st.rerun()
st.caption("Do not discuss labels with the other annotator until both of you have finished the task." if who != "adjudicator" else
           "Decide using the guide, not by majority. Record why in the note.")
