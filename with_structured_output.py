from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model

from dotenv import load_dotenv
load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

class UserProfile(BaseModel):
    name: str = Field(description="Full name of the user")
    age: int = Field(description="Age in years as an integer")
    is_student: bool = Field(description="True if the person is studying, else False")
    skills: list[str] = Field(description="List of technical skills")

structured_model = model.with_structured_output(UserProfile)

res2 = structured_model.invoke(
    "Fayza is a 22 year old software engineer skilled in Python, Genai and Docker."
)
print(res2)

#input token output token
