from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.llm import LLMChain
from langchain_classic.chains.sequential import SequentialChain, SimpleSequentialChain
from langchain_core.output_parsers import StrOutputParser
model = init_chat_model("groq:openai/gpt-oss-20b")

prompt = ChatPromptTemplate.from_messages(
    [("system", "You are a concise mobile phone expert. Answer in a small paragraph."),
     ("human", "Which company makes {MobileBrand} phones and where is it headquartered?")]
)
parser = StrOutputParser()

chain = prompt | model | parser

inputs = [
    {"MobileBrand": "Samsung"},
    {"MobileBrand": "Iphone"},
    {"MobileBrand": "Motorola"},
]

batch_result = chain.batch(inputs)

for item in batch_result:
    print(item)

