from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel , Field
from langgraph.graph import StateGraph , END , START

from langchain.chat_models import init_chat_model

from typing import TypedDict

class State(TypedDict):
    topic:str
    draft:str
    reviewer_feedback:str
    is_approved:bool
    attempt:int

model = init_chat_model("groq:openai/gpt-oss-20b")

class ReviewerFeedback(BaseModel):
    is_approved : bool = Field(description="Whether the draft is approved or not")
    feedback:str=Field(description="Feedback of draft to improve")


writer_prompt = ChatPromptTemplate.from_template("""
You are a LinkedIn copywriter. Write a post of about 150 words with a strong first line and a question at the end. No hashtags.

Topic: {topic}

Previous draft (empty on the first try): {draft}
Feedback from the reviewer (empty on the first try): {reviewer_feedback}

If the feedback is empty, write a new post on the topic.
If there is feedback, rewrite the previous draft and apply the feedback.
""")

reviewer_prompt = ChatPromptTemplate.from_template("""
You are a strict LinkedIn editor. Approve this post only if it has a strong first line,
short paragraphs, about 150 words, a question at the end and no hashtags.
Keep the feedback to 1 or 2 sentences.

Topic: {topic}
Draft: {draft}
""")

"""A chain is a prompt, then a model, then a parser. We build each chain once"""
writer_chain = writer_prompt | writer_llm | StrOutputParser()
reviewer_chain = reviewer_prompt | reviewer_llm.with_structured_output(ReviewerFeedback)


def writer_node(state:State)->dict:
    draft = writer_chain.invoke(state)
    return {"draft":draft,"attempt":state["attempt"] + 1}


def reviewer_node(state:State)->dict:
    review = reviewer_chain.invoke(state)
    return {"reviewer_feedback":review.feedback,"is_approved":review.is_approved}
