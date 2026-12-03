from dotenv import load_dotenv
load_dotenv()
from rich import print
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser,CommaSeparatedListOutputParser

model = init_chat_model("groq:openai/gpt-oss-20b")
commaparser = CommaSeparatedListOutputParser()

#print(commaparser.get_format_instruction())
res =model.invoke(f"give me 4 state of india + {commaparser.get_format_instructions()}")
ans = commaparser.invoke(res)

#strparser = StrOutputParser()
#ans = strparser.invoke(res)
print(ans)