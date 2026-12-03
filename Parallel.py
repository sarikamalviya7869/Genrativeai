from dotenv import load_dotenv

load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnablePassthrough


model = init_chat_model("groq:openai/gpt-oss-20b")
parser = StrOutputParser()


template1= ChatPromptTemplate.from_template("explain this {topic} to 5year kid in less than 50 words")
chain1  = template1 | model | parser
template2 =ChatPromptTemplate.from_template("explain this {topic} to expert person that why tech skills less than 50 words")
chain2  = template2|model |parser

parallel_chain = RunnableParallel(
    {
        "simple_answer" : chain1,
        "expert_explanation" : chain2,
         "orignal_topic" : RunnablePassthrough()
    }
)                   
print(RunnablePassthrough().invoke("hello world"))
result = parallel_chain.invoke({"topic":"cloud computing"})
print(result["orignal_topic"])
print("--------------------------------------")
print(result["simple_answer"])
print(result["expert_explanation"])