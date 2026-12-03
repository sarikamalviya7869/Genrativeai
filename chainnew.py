from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

template1 = ChatPromptTemplate.from_template("give me catchy company name make that {product} answer in one word")
model = init_chat_model("groq:openai/gpt-oss-20b")
parser = StrOutputParser()
chain1 = template1 | model | parser

template2 = ChatPromptTemplate.from_template("give me a cool tagline for this company: {company_name}. Give me one line")
chain2 = template2 | model | parser

chain = {"company_name": chain1} | chain2
res = chain.invoke({"product": "chairs"})
print(res)

