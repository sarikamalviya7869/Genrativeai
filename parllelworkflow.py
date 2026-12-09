from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict

class ResumeState(TypedDict):
    resume_text : str
    skills_score : int
    experience_score : int
    clarity_score : int

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


from pydantic import BaseModel, Field
class Score(BaseModel):
    score:int = Field(description="A whole number from 1 to 10")

model = init_chat_model("groq:openai/gpt-oss-120b", temperature=0)

def skills_node(state :ResumeState) -> dict:
    prompt = ChatPromptTemplate.from_template("""
              Read the following resume and judge how strong and relevant the technical skills are
              Give a score from 1 to 10, where 1 means weak and 10 means excellent.Resume:{resume_text}""")
    chain = prompt | model.with_structured_output(Score)
    result = chain.invoke({"resume_text":state["resume_text"]})
    return {"skills_score":result.score}

def experience_node(state :ResumeState) -> dict:
    prompt = ChatPromptTemplate.from_template("""Read the following resume and judge the projects, internships and work experience.
              Give a score from 1 to 10, where 1 means no real experience and 10 means excellent.Resume:{resume_text}""")
    chain = prompt | model.with_structured_output(Score)
    result = chain.invoke({"resume_text":state["resume_text"]})
    return {"experience_score":result.score}

def clarity_node(state :ResumeState) -> dict:
    prompt = ChatPromptTemplate.from_template("""Read the following resume and judge how clear, short and well written it is.
             Give a score from 1 to 10, where 1 means confusing and vague and 10 means very clear.Resume:{resume_text}""")
    chain = prompt | model.with_structured_output(Score)
    result = chain.invoke({"resume_text":state["resume_text"]})
    return {"clarity_score":result.score}


from langgraph.graph import StateGraph , START , END

graph = StateGraph(ResumeState)

graph.add_node("skill_node",skills_node)
graph.add_node("experience_node",experience_node)
graph.add_node("clarity_node",clarity_node)

graph.add_edge(START,"skill_node")
graph.add_edge(START,"experience_node")
graph.add_edge(START,"clarity_node")

graph.add_edge("skill_node",END)
graph.add_edge("experience_node",END)
graph.add_edge("clarity_node",END)


app = graph.compile()

sample_resume = """
    Riya Sharma. BCA student.
    Skills: Python, SQL, basic LangChain.
    Built a college chatbot with RAG.
    2 month internship.
    I am hard working and good in many things, looking for a job where I can grow.
    """
res = app.invoke({"resume_text":sample_resume})
print("skills_score:", res["skills_score"])
print("experience_score:", res["experience_score"])
print("clarity_score:", res["clarity_score"])