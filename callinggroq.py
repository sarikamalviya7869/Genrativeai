from groq import Groq
from rich import print
from dotenv import load_dotenv
load_dotenv()
import os

GROQ_API_KEY = os.getenv("GROQ_API_Key")
client = Groq(api_key="GROQ_API_Key")

res = client.chat.completions.create(
    model = "openai/gpt-oss-20b",
    messages= [
        {"role": "user",
         "content": "who is pm of india"
        }
    ],
)
print(res.choices[0].message.content)