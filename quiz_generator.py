
# AI QUIZ GENERATOR USING LANGGRAPH

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END, START
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import re

load_dotenv()

# LLM INITIALIZATION
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# SHARED STATE
class State(TypedDict):
    topic: str
    question: str
    correct_answer: str
    user_answer: str
    score: int
    count: int
    total_questions: int
    feedback: str


# --------------------------------------------------
# 1. QUESTION GENERATOR NODE
# --------------------------------------------------

def generate_question(state: State):

    print("\n[Question Generator Node]")

    prompt = f"""
    Generate one beginner-level multiple-choice question
    on the topic: {state['topic']}.

    Give exactly 4 options: A, B, C, D.

    Return in exactly this format:

    QUESTION: Write the question here.
    A. Option one
    B. Option two
    C. Option three
    D. Option four

    ANSWER: A

    Important:
    - Only one option must be correct.
    - ANSWER must contain only the correct letter.
    - Do not provide an explanation.
    """

    response = llm.invoke(prompt)

    # Extract text from AIMessage
    content = response.content.strip()

    # Extract correct answer
    match = re.search(
        r"ANSWER\s*:\s*([A-D])\b",
        content,
        re.IGNORECASE
    )

    if not match:
        raise ValueError(
            f"Could not extract answer from LLM response:\n{content}"
        )

    question = content[:match.start()].strip()
    answer = match.group(1).upper()

    print(question)

    return {
        "question": question,
        "correct_answer": answer
    }


# --------------------------------------------------
# 2. USER INPUT NODE
# --------------------------------------------------

def take_answer(state: State):

    print("\n[User Input Node]")

    while True:

        answer = input("Enter your answer (A/B/C/D): ").strip().upper()

        if answer in ["A", "B", "C", "D"]:
            break

        print("Invalid input! Please enter A, B, C or D.")

    return {
        "user_answer": answer
    }


# --------------------------------------------------
# 3. EVALUATION NODE
# --------------------------------------------------

def evaluate_answer(state: State):

    print("\n[Evaluation Node]")

    if state["user_answer"] == state["correct_answer"]:

        print("Correct answer!")

        return {
            "score": state["score"] + 1,
            "count": state["count"] + 1,
            "feedback": "Correct answer!"
        }

    else:

        print("Wrong answer!")

        print(
            f"The correct answer is: {state['correct_answer']}"
        )

        return {
            "count": state["count"] + 1,
            "feedback": "Wrong answer!"
        }


# --------------------------------------------------
# 4. CONDITIONAL EDGE FUNCTION
# --------------------------------------------------

def check_quiz(state: State) -> Literal["continue", "end"]:

    if state["count"] < state["total_questions"]:
        return "continue"

    else:
        return "end"


# --------------------------------------------------
# 5. FINAL RESULT NODE
# --------------------------------------------------

def final_result(state: State):

    print("\n[Final Result Node]")

    print("\n================================")
    print("         QUIZ COMPLETED!")
    print("================================")

    print(
        f"Your score: {state['score']}/{state['total_questions']}"
    )

    percentage = (
        state["score"] / state["total_questions"]
    ) * 100

    print(f"Percentage: {percentage:.2f}%")

    if percentage >= 80:
        print("Excellent performance!")

    elif percentage >= 50:
        print("Good job! Keep practicing.")

    else:
        print("Keep learning and try again!")

    print("================================")

    return {}


# --------------------------------------------------
# 6. BUILD LANGGRAPH
# --------------------------------------------------

builder = StateGraph(State)


# ADD NODES

builder.add_node("generate", generate_question)
builder.add_node("input", take_answer)
builder.add_node("evaluate", evaluate_answer)
builder.add_node("result", final_result)


# NORMAL EDGES

builder.add_edge(START, "generate")

builder.add_edge("generate", "input")

builder.add_edge("input", "evaluate")


# CONDITIONAL EDGES

builder.add_conditional_edges(
    "evaluate",
    check_quiz,
    {
        "continue": "generate",
        "end": "result"
    }
)

builder.add_edge("result", END)


# COMPILE GRAPH

graph = builder.compile()


# --------------------------------------------------
# 7. INITIAL STATE
# --------------------------------------------------

initial_state = {

    "topic": input("\nEnter quiz topic: ").strip(),

    "question": "",

    "correct_answer": "",

    "user_answer": "",

    "score": 0,

    "count": 0,

    "total_questions": 5,

    "feedback": ""
}


# --------------------------------------------------
# 8. INVOKE GRAPH
# --------------------------------------------------

if not initial_state["topic"]:

    print("Please enter a valid quiz topic.")

else:

    print("\nStarting AI Quiz Generator...\n")

    result = graph.invoke(
        initial_state,
        config={"recursion_limit": 50}
    )
