from langchain.chat_models import init_chat_model
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that helps users find information."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chatModel = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0)

chain = prompt | chatModel

session_store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

conversational_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

config = {"configurable": {"session_id": "demo_session"}}

response1 = conversational_chain.invoke({"input": "Hello, my name is André. How are you?"}, config=config)
print("Assistant: ", response1.content)

response2 = conversational_chain.invoke({"input": "Can you repeat my name?"}, config=config)
print("Assistant: ", response2.content)

response3 = conversational_chain.invoke({"input": "Can you repeat my name in a motivational phrase?"}, config=config)
print("Assistant: ", response3.content)
