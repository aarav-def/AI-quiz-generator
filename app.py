"""AI Quiz Generator: Streamlit frontend for your LangGraph backend."""
import ast
import os
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, model_validator

# ============ 1. CONNECT YOUR BACKEND HERE ============
BACKEND_FILE = Path(__file__).with_name("quiz_generator.py")
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def load_backend():
    """Load your state, nodes, edges and compiled graph without editing the file.
    A normal import would stop at input(), so the start-up code is skipped."""
    tree = ast.parse(BACKEND_FILE.read_text(encoding="utf-8"))
    tree.body = [
        node for node in tree.body
        if not isinstance(node, ast.If)
        and not (isinstance(node, ast.Assign)
                 and any(getattr(t, "id", "") == "initial_state" for t in node.targets))
    ]
    backend = {"__name__": "quiz_backend", "__file__": str(BACKEND_FILE)}
    exec(compile(tree, str(BACKEND_FILE), "exec"), backend)
    return backend


# ============ 2. STRUCTURED, VALIDATED OUTPUT ============
class QuizItem(BaseModel):
    question: str = Field(min_length=5)
    options: dict[str, str]
    answer: str
    explanation: str
    kind: str

    @model_validator(mode="after")
    def check_options(self):
        expected = ["A", "B"] if self.kind == "True/False" else ["A", "B", "C", "D"]
        if sorted(self.options) != expected or self.answer not in expected:
            raise ValueError("Wrong options or answer")
        if len(set(self.options.values())) != len(expected):
            raise ValueError("Duplicate options")
        return self


class QuizLLM:
    """Stands in for `llm` in your node: adds sidebar settings and validates replies."""
    def __init__(self, model, config):
        self.llm = ChatGroq(model=model, temperature=0, max_retries=5)
        self.config = config
        self.items = []

    def invoke(self, prompt):
        c = self.config
        rules = (f"\nThese settings override anything above that conflicts.\n"
                 f"Difficulty: {c['difficulty']}.\n"
                 "After the ANSWER line, add one line: EXPLANATION: why it is correct.\n")
        if c["kind"] == "True/False":
            rules += "Write a true/false statement with only: A. True and B. False\n"
        if c["instructions"]:
            rules += f"Extra instructions: {c['instructions']}\n"
        if self.items:
            rules += "Do not repeat these questions:\n" + "\n".join(
                i.question[:150] for i in self.items[-30:])

        for _ in range(3):   # validation with retries
            text = self.llm.invoke(prompt + rules).content.replace("**", "").strip()
            answer = re.search(r"ANSWER\s*:\s*([A-D])\b", text)
            if not answer:
                continue
            body = text[:answer.start()].strip()
            stem = re.split(r"^\s*A[.)]\s", body, maxsplit=1, flags=re.MULTILINE)[0]
            explanation = re.search(r"EXPLANATION\s*:\s*(.+)", text, re.DOTALL)
            try:
                item = QuizItem(
                    question=re.sub(r"^\s*QUESTION\s*:\s*", "", stem).strip(),
                    options=dict(re.findall(r"^\s*([A-D])[.)]\s*(.+)$", body, re.MULTILINE)),
                    answer=answer.group(1),
                    explanation=explanation.group(1).strip() if explanation else "Not provided.",
                    kind=c["kind"])
            except ValueError:
                continue
            if any(i.question == item.question for i in self.items):
                continue
            self.items.append(item)
            # Your node receives the format it expects
            return AIMessage(content=f"{body}\nANSWER: {item.answer}")
        raise ValueError("The model kept returning invalid questions. Try again.")


def friendly_error(error):
    text = str(error).lower()
    if "429" in text or "rate limit" in text or "rate_limit" in text:
        return "Groq rate limit reached. Wait a minute or choose fewer questions."
    if "401" in text or "api key" in text or "api_key" in text:
        return "Groq rejected the API key. Check your .env file."
    if "connection" in text:
        return "Could not connect to Groq. Check your internet connection."
    return f"Something went wrong: {error}"


# ============ 3. RUN YOUR COMPILED GRAPH ============
def generate_quiz(config):
    total = config["number"]
    llm = None
    with st.status("Preparing your quiz...", expanded=True) as status:
        try:
            st.write("✅ Topic processing")
            backend = load_backend()
            llm = QuizLLM(config["model"], config)
            backend["llm"] = llm
            # All questions are collected first, so your input node gets a placeholder
            backend["input"] = lambda prompt="": "A"
            bar, board = st.progress(0.0), st.empty()
            runs = dict.fromkeys(["generate", "input", "evaluate", "result"], 0)
            state = dict(topic=config["topic"], question="", correct_answer="", user_answer="",
                         score=0, count=0, total_questions=total, feedback="")
            for update in backend["graph"].stream(
                    state, {"recursion_limit": 3 * total + 10}, stream_mode="updates"):
                for node in update:
                    runs[node] += 1
                bar.progress(len(llm.items) / total, f"{len(llm.items)} of {total} validated")
                board.dataframe(pd.DataFrame({"Node": list(runs), "Runs": list(runs.values())}),
                                hide_index=True)
            st.write("✅ Question generation and validation")
            st.write("✅ Final quiz preparation")
            status.update(label="Quiz ready", state="complete")
        except Exception as error:
            status.update(label="Generation stopped", state="error")
            st.session_state.notice = friendly_error(error)
    return [item.model_dump() for item in llm.items] if llm else []


# ============ 4. SESSION STATE AND ACTIONS ============
ss = st.session_state
for key, value in dict(quiz=[], index=0, answers={}, submitted=False,
                       score=0, run=0, config={}, workflow="Idle").items():
    ss.setdefault(key, value)


def restart_attempt():
    ss.answers, ss.index, ss.submitted, ss.score = {}, 0, False, 0
    ss.run += 1


def reset_quiz():
    ss.quiz, ss.config, ss.workflow = [], {}, "Idle"
    restart_attempt()
    for key in ["topic", "difficulty", "number", "kind", "model", "instructions"]:
        ss.pop(key, None)


def save_answer(i, key):
    ss.answers[i] = ss[key]


def move(step):
    ss.index += step


def submit_quiz():
    """Score answered questions with your evaluate_answer node."""
    try:
        evaluate = load_backend()["evaluate_answer"]
        state = {"score": 0, "count": 0}
        for i, choice in ss.answers.items():
            state.update(evaluate({**state, "user_answer": choice,
                                   "correct_answer": ss.quiz[i]["answer"]}))
        ss.score, ss.submitted = state["score"], True
    except Exception as error:
        ss.notice = friendly_error(error)


# ============ 5. PAGE AND SIDEBAR ============
st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="wide")
load_dotenv(Path(__file__).with_name(".env"))

with st.sidebar:
    st.header("🧠 Quiz setup")
    topic = st.text_input("Topic", key="topic", placeholder="e.g. Operating systems")
    difficulty = st.select_slider("Difficulty", ["Easy", "Medium", "Hard"], key="difficulty")
    number = st.slider("Number of questions", 5, 50, key="number")
    kind = st.radio("Question type", ["MCQ", "True/False"], key="kind", horizontal=True)
    model = st.selectbox("Groq model", MODELS, key="model")
    instructions = st.text_area("Additional instructions (optional)", key="instructions")
    generate = st.button("✨ Generate Quiz", type="primary", width="stretch")
    st.button("↺ Reset Quiz", on_click=reset_quiz, width="stretch")
    st.caption(f"Workflow status: {ss.workflow}")

st.title("🧠 AI Quiz Generator")
st.caption("Build a quiz on any topic, test yourself and see where to improve.")

if generate:
    if len(topic.strip()) < 2:
        st.warning("Enter a topic with at least 2 characters.")
    elif not os.getenv("GROQ_API_KEY"):
        st.error("Add GROQ_API_KEY to your .env file.")
    elif not BACKEND_FILE.exists():
        st.error(f"Put {BACKEND_FILE.name} next to app.py.")
    else:
        config = dict(topic=topic.strip(), difficulty=difficulty, number=number, kind=kind,
                      model=model, instructions=instructions.strip())
        questions = generate_quiz(config)
        if questions:   # keeps partial quizzes if a rate limit interrupts
            ss.quiz, ss.config = questions, config
            ss.workflow = f"{len(questions)} of {number} questions ready"
            restart_attempt()
        else:
            ss.workflow = "Failed"

if "notice" in ss:
    st.error(ss.pop("notice"))

# ============ 6. HOME ============
if not ss.quiz:
    features = [("⚡ AI generation", "Fresh questions on your topic."),
                ("✅ Validation", "Badly formed questions are retried."),
                ("📊 Analysis", "Charts, explanations and CSV export.")]
    for column, (title, text) in zip(st.columns(3), features):
        with column.container(border=True):
            st.subheader(title)
            st.write(text)
    st.info("Choose your settings in the sidebar, then select Generate Quiz.")

# ============ 7. QUIZ ============
elif not ss.submitted:
    total, i = len(ss.quiz), ss.index
    item = ss.quiz[i]
    st.progress(len(ss.answers) / total, f"{len(ss.answers)} of {total} answered")
    with st.container(border=True):
        st.caption(f"Question {i + 1} of {total}")
        st.markdown(f"#### {item['question']}")
        letters = sorted(item["options"])
        key = f"answer_{ss.run}_{i}"
        st.radio("Your answer", letters,
                 index=letters.index(ss.answers[i]) if i in ss.answers else None,
                 format_func=lambda x: f"{x}. {item['options'][x]}",
                 key=key, on_change=save_answer, args=(i, key))
    left, right = st.columns(2)
    left.button("⬅ Previous", on_click=move, args=(-1,), disabled=i == 0, width="stretch")
    right.button("Next ➡", on_click=move, args=(1,), disabled=i == total - 1, width="stretch")
    missing = total - len(ss.answers)
    allowed = True
    if missing:
        allowed = st.checkbox(f"Submit with {missing} unattempted question(s)", key=f"ok_{ss.run}")
    st.button("Submit Quiz", type="primary", on_click=submit_quiz, disabled=not allowed)

# ============ 8. RESULTS ============
else:
    total, attempted, score = len(ss.quiz), len(ss.answers), ss.score
    percentage = score / total * 100
    accuracy = score / attempted * 100 if attempted else 0
    counts = {"Correct": score, "Incorrect": attempted - score, "Unattempted": total - attempted}

    if percentage >= 80:
        st.success("Excellent performance!")
        st.balloons()
    elif percentage >= 50:
        st.info("Good job! Keep practicing.")
    else:
        st.warning("Keep learning and try again!")

    values = [("Score", f"{score}/{total}"), ("Percentage", f"{percentage:.1f}%"),
              ("Accuracy", f"{accuracy:.1f}%"), *counts.items()]
    for column, (label, value) in zip(st.columns(len(values)), values):
        column.metric(label, value, border=True)

    st.plotly_chart(px.pie(names=list(counts), values=list(counts.values()), hole=0.6,
                           color=list(counts), color_discrete_map={
                               "Correct": "#22c55e", "Incorrect": "#ef4444",
                               "Unattempted": "#94a3b8"}))

    rows = []
    st.subheader("Answer analysis")
    for i, item in enumerate(ss.quiz):
        choice = ss.answers.get(i)
        result = ("Unattempted" if choice is None
                  else "Correct" if choice == item["answer"] else "Incorrect")
        mine = f"{choice}. {item['options'][choice]}" if choice else "-"
        right_answer = f"{item['answer']}. {item['options'][item['answer']]}"
        rows.append({"Question": item["question"], "Your answer": mine,
                     "Correct answer": right_answer, "Result": result,
                     "Explanation": item["explanation"]})
        icon = {"Correct": "✅", "Incorrect": "❌", "Unattempted": "➖"}[result]
        with st.expander(f"{icon} Question {i + 1}: {result}"):
            st.markdown(item["question"])
            st.write(f"Your answer: {mine}")
            st.success(f"Correct answer: {right_answer}")
            st.info(item["explanation"])

    data = pd.DataFrame(rows)
    a, b, c = st.columns(3)
    a.button("🔁 Retry Quiz", on_click=restart_attempt, width="stretch")
    b.button("🆕 Generate New Quiz", on_click=reset_quiz, width="stretch")
    c.download_button("⬇ Download CSV", data.to_csv(index=False).encode("utf-8-sig"),
                      "quiz_results.csv", "text/csv", width="stretch")