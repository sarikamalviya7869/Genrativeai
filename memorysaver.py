from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model


from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages:Annotated[list,add_messages]

model = init_chat_model("groq:openai/gpt-oss-20b")
def chatbot_node(state:ChatState):
    response = model.invoke(state["messages"])
    return{"messages":[response]}

from langgraph.graph import StateGraph ,START,END

graph = StateGraph(ChatState)
graph.add_node("chatnode",chatbot_node)
graph.add_edge(START,"chatnode")
graph.add_edge("chatnode",END)

from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
app = graph.compile(checkpointer= memory)

config = {"configurable": {"thread_id": "dhruv_chat_1"}}

while True:
    question = input("You: ")
    if question == "exit":
        break
    res = app.invoke({"messages": [("human", question)]}, config=config)   # only the new message
    print("AI:", res["messages"][-1].content)


#checkpoints = list(memory.list(config))

