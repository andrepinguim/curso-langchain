from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

gemini = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0.5, verbose=True)
answer = gemini.invoke("Hello world!")

print(answer.content)