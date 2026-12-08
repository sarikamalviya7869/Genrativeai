from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    raw_input: str
    edited_text: str
    script_text: str
    final_text: str


model = init_chat_model("groq:openai/gpt-oss-20b")


def editor_node(state: State):
    """Stage 1: fix grammar/spelling of the Hinglish input"""
    prompt = ChatPromptTemplate.from_template("""
        You are an expert copyeditor.
        Fix the grammar and spelling of the Hinglish text below. Keep it in Hinglish, do not translate.
        Keep the meaning and the tone.
        Return only the edited text.
        Text: {text}""")
    chain = prompt | model | StrOutputParser()
    text = chain.invoke({"text": state["raw_input"]})
    return {"edited_text": text}


def scriptwriter_node(state: State):
    """Stage 2: turn the clean text into a short video script"""
    prompt = ChatPromptTemplate.from_template("""
        You are a YouTube scriptwriter.
        Turn the text below into a short, punchy video script that sounds like a person speaking.
        Keep it in Hinglish.
        Start with a strong hook, then give the key points, and end with a short closing line.
        Return only the script.
        Text: {text}""")
    chain = prompt | model | StrOutputParser()
    text = chain.invoke({"text": state["edited_text"]})
    return {"script_text": text}


def translator_node(state: State):
    """Stage 3: translate the Hinglish script into natural English"""
    prompt = ChatPromptTemplate.from_template("""
        You are a professional translator.
        Translate the Hinglish script below into natural, simple English.
        Do not translate word by word. Keep the energy high.
        Return only the English script.
        Script: {text}""")
    chain = prompt | model | StrOutputParser()
    text = chain.invoke({"text": state["script_text"]})
    return {"final_text": text}


graph = StateGraph(State)
graph.add_node("editor", editor_node)
graph.add_node("scriptwriter", scriptwriter_node)
graph.add_node("translator", translator_node)

graph.add_edge(START, "editor")
graph.add_edge("editor", "scriptwriter")
graph.add_edge("scriptwriter", "translator")
graph.add_edge("translator", END)

workflow = graph.compile()

result = workflow.invoke({"raw_input": "subha jldi uthke walk pe jao, mind fresh rehta hai aur body bhi strong. "
                                        "pani khub piyo, ghar ka khana kao aur 8 ghnte soo, healty rehna hai to bas itna kaafi hai"})
print(result["final_text"])