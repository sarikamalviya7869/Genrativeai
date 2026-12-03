from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser

model = init_chat_model(model="groq:openai/gpt-oss-20b")

prompt = ChatPromptTemplate.from_template("What is the capital of {state}? Answer in one short sentence.")

parser = StrOutputParser()


chain = prompt | model | parser
for chunk in chain.stream({"state":"Maharashtra"}):
    print(chunk,end="",flush=True)