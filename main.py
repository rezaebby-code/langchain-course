import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")

    my_topic = """
Between 1832 and 1839, the Scottish inventor Robert Anderson developed a crude electric carriage.[32]

The following experimental electric cars appeared during the 1880s:

In 1881, Gustave Trouvé presented an electric car driven by an improved Siemens motor at the Exposition internationale d'Électricité de Paris.[33]
In 1882 Werner von Siemens presented the Electromote, the world's first trolleybus, in Berlin.
In 1884, Thomas Parker built an electric car in Wolverhampton, England, using his own specially designed high-capacity rechargeable batteries, although the only documentation is a photograph from 1895.[34][35][36]
In 1888, the German inventor Andreas Flocken designed the Flocken Elektrowagen, regarded as the first "real" electric car.[37][38][39]
In 1890, William Morrison introduced the first practical electric car to the United States.[40]
Electricity was among the preferred methods for automobile propulsion in the late 19th and early 20th centuries, providing a level of comfort and an ease of operation that could not be achieved by the era's internal combustion cars.[41] The electric vehicle fleet then peaked at approximately 30,000 vehicles.[42]
"""
    summary_template = """
    given the topic {topic} about an object I want you to create:
    1. A short summary
    2. two interesting facts about them
    """
    summary_prompt_template = PromptTemplate(
        input_variables=["topic"], template=summary_template
        )

    llm = ChatOpenAI(temperature=0, model="gpt-4.1-mini")
#    llm = ChatOllama(temperature=0, model="qwen3.5:0.8b")
#    llm = ChatOllama(temperature=0, model="gemma3:270m")

    chain = summary_prompt_template | llm
    response = chain.invoke(input={"topic": my_topic})
    
    print(response.content)
    print(response.usage_metadata)
    print(response.response_metadata)
    

if __name__ == "__main__":
    main()
