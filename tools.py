from dotenv import load_dotenv

load_dotenv()
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage ,SystemMessage  ,ToolMessage
from rich import print
import requests
@tool
def add(a:int , b:int) -> int:
    """this function do sum of two numbers a+b"""
    return a+b
add.invoke({'a': 99989787, 'b': 29744232})

@tool                    
def multiply(a:int , b:int) -> int:
    """this function do multiply of two numbers a*b"""
    return a*b

@tool
def get_crypto_price(symbol: str, currency: str) -> str:
    """Get the current price of one coin. symbol is the coin symbol, like BTC, ETH or DOGE. currency is USD or INR."""
    url = f"https://api.coinbase.com/v2/prices/{symbol}-{currency}/spot"
    response = requests.get(url)
    data = response.json()
    return data["data"]["amount"]

tools = [add , multiply , get_crypto_price]

model = init_chat_model("groq:openai/gpt-oss-20b")
model_with_tools = model.bind_tools(tools)

tools_with_name= {}
# {'multiply':mulitpy,'add':add}
for t in tools:
    tools_with_name[t.name] = t
# print(tools_with_name)

messages = [SystemMessage(content="You are chatbot that answers query and equations from given tools multiply tool is there and add tool is there and get_crypto_price for crypto price and answer crpyto default in INR ")]

# tool_calls is list 
while True:
    prompt = input("human: enter exit to leave ")
    if prompt == "exit":
        break
    messages.append(HumanMessage(content=prompt))
    ai_message = model_with_tools.invoke(messages)
    messages.append(ai_message)
    tool_calls = ai_message.tool_calls
    
    for tool in tool_calls:
        print("tool calling")
        tool_name = tool["name"]
        argument = tool["args"]
        tool_ref = tools_with_name[tool_name]            
        tool_output = tool_ref.invoke(argument)
        print(f"tool outout {tool_output}")
        messages.append(ToolMessage(content=tool_output ,
                                      tool_call_id=tool["id"]))
    res = model_with_tools.invoke(messages)
    messages.append(res)
    print(f"ai: {res.content}")

    
print(messages)