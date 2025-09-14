from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

@tool("calculator", return_direct=False)
def calculator(expression: str) -> str:
    """Evaluate a simple mathematical expression and return the result as a string."""
    try:
        result = eval(expression) # be careful with eval in production code. it's a security risk.
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

@tool("web_search_mock")
def web_search_mock(query: str) -> str:
    """Returns the capital of a given country if it exists in the mock data."""
    
    data = {"Brazil": "Brasília", "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "United States": "Washington, D.C."}
    
    for country, capital in data.items():
        if country.lower() in query.lower():
            return f"The capital of {country} is {capital}."
    
    return "I don't know the capital of that country."

llm = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0)
tools = [calculator, web_search_mock]

prompt = PromptTemplate.from_template("""
You are an assistant that can use tools to answer questions. 
You MUST use the available tools to get information. Do NOT answer based on prior knowledge.
ALWAYS TRUST the tool's output, even if it seems wrong
You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

IMPORTANT RULES:
- You MUST use tools to get information, even if you think you know the answer
- Each step should contain EITHER (Thought + Action + Action Input) OR (Thought + Final Answer), NEVER both
- After writing Action and Action Input, you MUST stop and wait for the Observation
- Only provide Final Answer after you have received all necessary Observations from tools
- Do not include any markdown formatting in your response

Begin!

Question: {input}
{agent_scratchpad}""")
agent_chain = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor.from_agent_and_tools(
    agent=agent_chain,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=5)

print(agent_executor.invoke({"input": "What is the capital of Brazil?"}))
# print(agent_executor.invoke({"input": "What is the capital of Iran?"}))
# print(agent_executor.invoke({"input": "How much is 12 * 3?"}))