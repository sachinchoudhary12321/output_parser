from langchain_ollama import OllamaLLM
# Backup plan if the above fails
from langchain_classic.output_parsers import StructuredOutputParser
from langchain_classic.output_parsers import ResponseSchema
from langchain_core.prompts import PromptTemplate

model = OllamaLLM(
    base_url="http://localhost:11434",
    model="llama2"
)

schemas = [
    ResponseSchema(name='fact1', description='fact 1 about the topic'),
    ResponseSchema(name='fact2', description='fact 2 about the topic'),
    ResponseSchema(name='fact3', description='fact 3 about the topic')
]

parser = StructuredOutputParser.from_response_schemas(schemas)

template = PromptTemplate(
    template="""
Give 3 facts about {topic}

{format_instruction}

Return only structured output.
""",
    input_variables=['topic'],
    partial_variables={
        'format_instruction': parser.get_format_instructions()
    }
)
chain = template|model|parser
result = chain.invoke({'topic':'black hole'})

print(result)

# prompt = template.format(topic='black hole')

# result = model.invoke(prompt)

# final_result = parser.parse(result)

# print(final_result)