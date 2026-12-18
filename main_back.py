import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI 

load_dotenv()


def main():
    print("Hello from langchain-course!")

    my_information = """
    Babak Ayazifar joined the EECS faculty at UC Berkeley in 2005, where he is now a Teaching Professor. He earned his BS in EE from Caltech, and his SM and PhD in EECS from MIT. His dissertation, Graph Spectra and Modal Dynamics of Oscillatory Networks, uses spectral graph theory to explore how a network's topology influences its dynamics.


    At MIT, Babak received the Harold L. Hazen Award for outstanding teaching (1995). He advanced to the rank of Instructor-G, which conferred teaching assignments ordinarily reserved for faculty (1996). He won the Goodwin Medal—MIT's most prestigious award for a graduate student who "has performed above and beyond the norm, and whose teaching efforts can truly be characterized as `conspicuously effective'" (1999). In spring 2002, he was appointed as a Senior Lecturer in MIT’s School of Engineering, teaching a graduate course in Digital Signal Processing.
    """
    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """
    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
        )

    llm = ChatOpenAI(temperature=0.5, model="gpt-4.1-mini")

    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": my_information})
    print(response.content)

    

if __name__ == "__main__":
    main()
