from langchain_ollama import OllamaLLM
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_community.chat_models import ChatOllama
from typing import TypedDict
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = OllamaLLM(
    base_url="http://localhost:11434",
    model="llama2"
)
template1 = PromptTemplate(
    template="write a detail report on {topic}",
    input_variables=['topic']
)
template2 = PromptTemplate(
    template="write a 5 line summary on {text}",
    input_variables=['text']
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic':'black hole'})

print(result)