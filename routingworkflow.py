from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict, Literal
from langchain.chat_models import init_chat_model
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    question: str
    route: str
    answer: str


class Route(BaseModel):
    route: Literal["academics", "hostel", "chitchat"]


model = init_chat_model("groq:openai/gpt-oss-20b")
router_model = model.with_structured_output(Route)


def router_node(state: State):
    """Read the question and pick a branch"""
    decision = router_model.invoke(
        "Classify this student question. "
        "academics = courses, grades, credits, CGPA. "
        "hostel = hostel, mess, rooms, fees. "
        "chitchat = greetings and small talk.\n\n"
        f"Question: {state['question']}"
    )
    return {"route": decision.route}


def academics_node(state: State):
    reply = model.invoke(f"You are an academic advisor. Answer in 2 sentences.\n\n{state['question']}")
    return {"answer": reply.content.strip()}


def hostel_node(state: State):
    reply = model.invoke(f"You are a hostel warden. Answer in 2 sentences.\n\n{state['question']}")
    return {"answer": reply.content.strip()}


def chitchat_node(state: State):
    reply = model.invoke(f"Reply in one friendly sentence.\n\n{state['question']}")
    return {"answer": reply.content.strip()}


def pick_branch(state: State) -> str:
    return state["route"]


graph = StateGraph(State)

graph.add_node("router", router_node)
graph.add_node("academics", academics_node)
graph.add_node("hostel", hostel_node)
graph.add_node("chitchat", chitchat_node)

graph.add_edge(START, "router")
graph.add_conditional_edges("router", pick_branch, ["academics", "hostel", "chitchat"])
graph.add_edge("academics", END)
graph.add_edge("hostel", END)
graph.add_edge("chitchat", END)

workflow = graph.compile()


for question in ["How is CGPA calculated?", "What time does the mess open?", "Hello, how are you?"]:
    result = workflow.invoke({"question": question})
    print(f"Q: {question}")
    print(f"route: {result['route']}")
    print(f"A: {result['answer']}\n")