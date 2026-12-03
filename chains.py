from dotenv import load_dotenv

load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.llm import LLMChain
from langchain_classic.chains.sequential import SequentialChain, SimpleSequentialChain

template1 = ChatPromptTemplate.from_template("give me catchy company name make that {product} answer in one word")
model = init_chat_model("openai/gpt-oss-20b", model_provider="groq")
chain1 = LLMChain(llm=model , prompt=template1 )
res = chain1.run("Chairs")
print(res)

template2 = ChatPromptTemplate.from_template("give me cool tagline for this{product} give me one line ")
chain2 = LLMChain(llm=model , prompt= template2)


main_chain = SimpleSequentialChain(chains=[chain1, chain2])
res = main_chain.run("chairs")
print(res)