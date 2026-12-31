import streamlit as st
import config
from rag import Chatbot

st.set_page_config(page_title="Student Support Chatbot")
st.title("Student support chatbot")
st.caption("Preliminary guidance only. This is not counselling or diagnosis. In an emergency, contact emergency services.")


@st.cache_resource
def load():
    return Chatbot()


def details(r):
    if r["mode"] == "answer":
        st.caption("Sources: " + ", ".join(sorted({f"{h['file']} ({h['type']})" for h in r["hits"]})))
        if r["info"]["referrals"]:
            st.info("Who can help further: " + ", ".join(r["info"]["referrals"]))
    with st.expander("How this answer was produced"):
        st.write({"decision": r["mode"], "ontology concerns": r["concerns"], "ontology knowledge": r["info"],
                  "expanded query": r["query"], "model": config.LLM_MODEL})
        for h in r["hits"]:
            st.markdown(f"**{h['id']}** similarity {h['score']}, ontology boost {h['boost']}")
            st.text(h["text"])
        if r["prompt"]:
            st.code(r["prompt"], language=None, wrap_lines=True)


with st.sidebar:
    use_onto = st.toggle("Use ontology", value=True)
    st.write("Urgent help: " + config.CRISIS_CONTACT)
    st.write("Chats stay on this computer and are not saved. Do not enter names or ID numbers.")
    if st.button("Clear chat"):
        st.session_state.clear()

history = st.session_state.setdefault("history", [])
for question, result in history:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        st.markdown(result["text"])
        details(result)

if question := st.chat_input("Ask about study, exams, wellbeing or support services"):
    st.chat_message("user").write(question)
    previous = history[-1][0] if history and history[-1][1]["mode"] == "clarify" else ""
    try:
        with st.spinner("Thinking..."):
            result = load().answer(question, previous, use_onto)
    except Exception as e:
        st.error(f"Something failed: {e}. Check that Ollama is running and that you ran ingest.py.")
        st.stop()
    history.append((question, result))
    with st.chat_message("assistant"):
        st.markdown(result["text"])
        details(result)
