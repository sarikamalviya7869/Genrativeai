from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage,AIMessage,SystemMessage
model = init_chat_model("groq:openai/gpt-oss-20b")
history= [SystemMessage(content= "You are a funny chatbot because the user is a child.")]
while True:
    prompt= input("human :(enter exit to stop)")
    history.append(HumanMessage(content=prompt))

    if prompt=="exit":
        break
    res = model.invoke(history)
    history.append(AIMessage(content = res.content))
    print(f"ai: {res.content}")
print(history)


 