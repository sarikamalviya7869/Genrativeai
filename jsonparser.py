from dotenv import load_dotenv
load_dotenv()
from rich import print
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import StrOutputParser,CommaSeparatedListOutputParser
model = init_chat_model("groq:openai/gpt-oss-20b")

jsonparser = JsonOutputParser()

print(jsonparser.get_format_instructions())
res =model.invoke(f"give me 4 state of india + {jsonparser.get_format_instructions()}")
ans = jsonparser.invoke(res)
print(ans)
