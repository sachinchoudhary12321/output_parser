from langchain_ollama import OllamaLLM
from langchain_community.chat_models import ChatOllama
from typing import TypedDict
from langchain_core.prompts import PromptTemplate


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

prompt1 = template1.invoke({'topic':'black hole'})

result = model.invoke(prompt1)

prompt2 = template2.invoke({'text':result})

result2 = model.invoke(prompt2)

print(result2)