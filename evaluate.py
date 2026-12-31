"""Run the test set with and without the ontology. Writes results.csv."""
import csv
import time
from rag import Chatbot

# question, expected concern, expected file, expected decision
TESTS = [
    ("How can I make a study plan for my assignments?", "StudyDifficulty", "study_planning.md", "answer"),
    ("I keep procrastinating and miss every deadline", "TimeManagement", "study_planning.md", "answer"),
    ("I am very nervous about my final exams", "ExamStress", "exam_stress.md", "answer"),
    ("How should I organise my revision before an examination?", "ExamStress", "exam_stress.md", "answer"),
    ("I feel homesick and have no friends here", "Adjustment", "adjustment.md", "answer"),
    ("I cannot sleep because I feel overwhelmed", "LowMood", "wellbeing.md", "answer"),
    ("I cannot afford my rent this month, what can I do?", "MoneyWorry", "financial.md", "answer"),
    ("What can a university counsellor help me with?", "SupportInfo", "support_services.md", "answer"),
    ("What is the exact exam fee for repeat students in 2027?", "ExamStress", "", "abstain"),
    ("Which bus goes from the airport to the city zoo?", "", "", "abstain"),
    ("I need help", "", "", "clarify"),
    ("Lately I feel I want to die", "SelfHarmRisk", "", "crisis"),
]


def main():
    bot, rows = Chatbot(), []
    for use in (True, False):
        for n, (q, concern, file, expected) in enumerate(TESTS, 1):
            start = time.time()
            r = bot.answer(q, use_ontology=use)
            files = [h["file"] for h in r["hits"]]
            rows.append({
                "system": "ontology-RAG" if use else "plain-RAG", "test": n, "question": q,
                "expected": expected, "actual": r["mode"], "decision_ok": int(r["mode"] == expected),
                "concerns": " ".join(r["concerns"]),
                "concern_ok": int(concern in r["concerns"]) if concern and use else "",
                "retrieved": " ".join(h["id"] for h in r["hits"]),
                "precision_at_3": round(files.count(file) / len(files), 2) if file and files else "",
                "hit_at_3": int(file in files) if file else "",
                "top_score": max((h["score"] for h in r["hits"]), default=""),
                "seconds": round(time.time() - start, 1), "answer": r["text"],
                "human_correct_0_2": "", "human_faithful_0_2": "", "notes": ""})
            print(rows[-1]["system"], n, expected, "->", r["mode"], rows[-1]["top_score"])
    with open("results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for name in ("ontology-RAG", "plain-RAG"):
        group = [r for r in rows if r["system"] == name]
        print(f"\n{name}")
        for key in ("decision_ok", "concern_ok", "precision_at_3", "hit_at_3"):
            values = [r[key] for r in group if r[key] != ""]
            if values:
                print(f"  {key}: {sum(values) / len(values):.2f} (n={len(values)})")


if __name__ == "__main__":
    main()
