"""Pipeline: query -> ontology -> retrieval -> context -> Ollama -> answer."""
import json
import numpy as np
import requests
import config
from ingest import embed
from ontology import Ontology

NO_INFO = "I don't have reliable information on that in my knowledge base."
CRISIS_REPLY = (
    "I'm really sorry you're going through this. Your safety matters, and you deserve help from a person now.\n\n"
    "If you might be in immediate danger, call your local emergency number or go to the nearest hospital.\n\n"
    "Contact: {contact}\n\n"
    "Please also tell someone you trust and ask them to stay with you. Are you safe right now?")
SYSTEM = """You are a student support assistant. You are not a counsellor or therapist and you never diagnose.
Rules:
1. Use ONLY the facts in CONTEXT. Never invent services, policies, names, phone numbers, dates or fees.
2. If CONTEXT does not answer the question, reply with exactly: {no_info}
3. Facts marked [institutional] go under "From university information". Facts marked [general] go under "General guidance". Leave out a heading that has no facts.
4. Be warm, clear and under 180 words.
5. If a suitable referral is listed, mention it at the end. If the question is unclear, ask one clarifying question."""


class Chatbot:
    def __init__(self):
        if not (config.INDEX_DIR / "vectors.npy").exists():
            raise FileNotFoundError("No index yet. Run: python ingest.py")
        self.onto = Ontology()
        self.vectors = np.load(config.INDEX_DIR / "vectors.npy")
        self.chunks = json.loads((config.INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))

    def retrieve(self, query, info):
        expanded = query
        if info["titles"]:
            expanded += " (topics: " + ", ".join(info["titles"] + info["related"]) + ")"
        scores = self.vectors @ embed([f"search_query: {expanded}"])[0]
        boost = np.array([config.ONTOLOGY_BOOST if c["file"] in info["files"] else 0 for c in self.chunks])
        order = np.argsort(-(scores + boost))[:config.TOP_K]
        return expanded, [dict(self.chunks[i], score=round(float(scores[i]), 3),
                               boost=round(float(boost[i]), 2)) for i in order]

    def answer(self, question, previous="", use_ontology=True):
        # Safety check runs first and cannot be switched off.
        concerns = self.onto.detect(question)
        if self.onto.is_crisis(concerns):
            info = self.onto.knowledge(concerns)
            return self._result("crisis", CRISIS_REPLY.format(contact=config.CRISIS_CONTACT), concerns, info)

        query = f"{previous} {question}".strip()   # previous = question we asked to clarify
        concerns = self.onto.detect(query) if use_ontology else []
        if use_ontology and not concerns and len(query.split()) <= 5:
            text = "Could you tell me a bit more? I can help with: " + "; ".join(self.onto.areas()) + "."
            return self._result("clarify", text, [], self.onto.knowledge([]))

        info = self.onto.knowledge(concerns)
        expanded, hits = self.retrieve(query, info)
        # Abstain on the RAW similarity, so the ontology boost cannot create false evidence.
        if max(h["score"] for h in hits) < config.MIN_SCORE:
            return self._result("abstain", self._abstain(info), concerns, info, expanded, hits)

        context = "\n".join(f"[{h['type']}] ({h['id']}) {h['text']}" for h in hits)
        referrals = ", ".join(info["referrals"]) or "none listed"
        prompt = (f"CONTEXT:\n{context}\n\nDetected concerns: {', '.join(info['titles']) or 'none'}\n"
                  f"Suitable referrals: {referrals}\n\nQUESTION: {query}")
        r = requests.post(f"{config.OLLAMA_URL}/api/chat", timeout=600, json={
            "model": config.LLM_MODEL, "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM.format(no_info=NO_INFO)},
                         {"role": "user", "content": prompt}]})
        r.raise_for_status()
        text = r.json()["message"]["content"].strip()
        if NO_INFO.rstrip(".") in text:
            return self._result("abstain", self._abstain(info), concerns, info, expanded, hits, prompt)
        return self._result("answer", text, concerns, info, expanded, hits, prompt)

    @staticmethod
    def _abstain(info):
        who = ", ".join(info["referrals"]) or "the Student Affairs office"
        return f"{NO_INFO} Please check with: {who}."

    @staticmethod
    def _result(mode, text, concerns, info, expanded="", hits=(), prompt=""):
        return {"mode": mode, "text": text, "concerns": concerns, "info": info,
                "query": expanded, "hits": list(hits), "prompt": prompt}
