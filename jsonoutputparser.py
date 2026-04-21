from langchain_ollama import OllamaLLM
from langchain_community.chat_models import ChatOllama
from typing import TypedDict
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser


model = OllamaLLM(
    base_url="http://localhost:11434",
    model="llama2"
)

parser = JsonOutputParser()

template = PromptTemplate(
    template="give me the name, age and city of a fictional person \n {format_instruction}",
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()} # because it runs before run time
)
# 1st method
# prompt = template.format()
# result = model.invoke(prompt)

# final_result = parser.parse(result)

# print(final_result['name'])
# print(type(final_result))

# 2nd method

chain = template|model|parser
result = chain.invoke({})# we can't decide the schemas in json schemas

print(result)
