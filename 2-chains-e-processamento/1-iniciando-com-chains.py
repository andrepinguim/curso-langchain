from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

question_template = PromptTemplate(
    input_variables=["name"],
    template="Hi! I'm {name}! Tell me a joke with my name.",
)

model = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0.5, verbose=True)

chain = question_template | model
result = chain.invoke({"name": "Andre"})
print(result.content)
