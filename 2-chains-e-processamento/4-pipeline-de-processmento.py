from langchain.prompts import PromptTemplate
from langchain.chat_models import init_chat_model
from langchain_core.runnables import chain
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

template_translate = PromptTemplate(
    input_variables=["initial_text"],
    template="Translate the following text to en-US.\n ```{initial_text}```",
)

template_summary = PromptTemplate(
    input_variables=["text"],
    template="Translate the following text in 4 words.\n ```{text}```",
)

llm_en = init_chat_model("gemini-2.0-flash", model_provider="google_genai", temperature=0, verbose=True)

translate = template_translate | llm_en | StrOutputParser()
pipeline = {"text": translate} | template_summary | llm_en | StrOutputParser()

result = pipeline.invoke({"initial_text": "Langchain é um framework para desenvolvimento de aplicações de IA."})
print(result)
