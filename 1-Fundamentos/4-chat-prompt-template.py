from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

system = ("system", "You are a helpful assistant that answers questions in a {style} style. You ALWAYS will answer in pt-BR")
user = ("user", "{question}")

chat_prompt = ChatPromptTemplate([system, user])
messages = chat_prompt.format_messages(style="funny", question="Who is Alan Turing?")

for message in messages:
    print(f"{message.type}: {message.content}")

gemini = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0.5, verbose=True)
answer = gemini.invoke(messages)

print(answer.content)