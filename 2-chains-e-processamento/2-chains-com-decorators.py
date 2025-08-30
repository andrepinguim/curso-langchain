from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate
from langchain_core.runnables import chain
from dotenv import load_dotenv

load_dotenv()

@chain
def square(input_dict: dict) -> dict:
    x = input_dict["x"]
    return {"square_result": x * x}

question_template = PromptTemplate(
    input_variables=["square_result"],
    template="Tell me about the number {square_result}.",
)

model = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0.5, verbose=True)

chain = square | question_template | model

result = chain.invoke({"x": 4})
print(result.content)
