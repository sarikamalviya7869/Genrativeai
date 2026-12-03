from dotenv import load_dotenv
load_dotenv()


from langchain.chat_models import init_chat_model
model = init_chat_model("groq:openai/gpt-oss-20b")
state = input("enter the state:")
# res = model.invoke(f"what is the capital of {state}?") # prompt template
# print (res.content)

from langchain_core.prompts import PromptTemplate
template1 = PromptTemplate.from_template("What is the capital of {state}?")
prompt = template1.invoke({"state": state})
res = model.invoke(prompt)
print(res.content)

from langchain_core.prompts import ChatPromptTemplate
template = ChatPromptTemplate.from_template("what is the capital of {state}?")
prompt = template.invoke({"state": state})
res = model.invoke(prompt)
print(res.content)
print (template)

from langchain_core.prompts import ChatPromptTemplate
template = ChatPromptTemplate.from_messages([("system", "Answer in one word"), ("human", "what is the capital of {state}?")])
prompt = template.invoke({"state": "Punjab"})
res = model.invoke(prompt)
print(res.content)