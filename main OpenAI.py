import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI 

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

In 1897, electric cars found commercial use as taxis in Britain and in the United States. In London, Bersey electric cabs were the first self-propelled vehicles for hire at a time when cabs were horse-drawn.[43] In 1897, New York City had a fleet of twelve hansom cabs and one brougham, based on the Electrobat II, introduced as part of a project partly funded by the Philadelphia Electric Storage Battery Company.[44] During the 20th century, the main US manufacturers of electric vehicles included Anthony Electric, Baker, Columbia, Anderson, Edison, Riker, Milburn Wagon Company (Milburn Light Electric), Bailey Electric, and Detroit Electric.[45][46]

Six electric cars held the land speed record in the 19th century.[47] The last was the rocket-shaped La Jamais Contente, driven by Camille Jenatzy, which broke the 100 km/h (62 mph) speed barrier by reaching a top speed of 105.88 km/h (65.79 mph) in 1899.

Electric cars remained popular until advances in internal-combustion engine (ICE) cars left them behind.[40] At the time, the shorter refueling times and lower production costs of ICE vehicles made them more attractive to consumers than electric cars. A decisive moment came with the 1912 introduction of the electric starter motor[48] that replaced laborious and dangerous methods such as hand-cranking.    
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

    chain = summary_prompt_template | llm
    response = chain.invoke(input={"topic": my_topic})
    
    print(response.content)
    print(response.usage_metadata)
    print(response.response_metadata)
    

if __name__ == "__main__":
    main()
