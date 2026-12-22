from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
# from tavily import TavilyClient
from langchain_tavily import TavilySearch

# tavily = TavilyClient()


class Source(BaseModel):
    """Schema for a source used by the agent

    Args:
        BaseModel (_type_): _description_
    """

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and source

    Args:
        BaseModel (_type_): _description_
    """

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of source used to geneerate the answer"
    )


'''
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query (str): _description_

    Returns:
        str: _description_
    """
    print(f"Searching for {query}")
#    return "Tokyo waether is sunny"
    return tavily.search(query = query)
'''
'''
class GoogleDriveItem(BaseModel):
    """Schema for items in Google Drive Directory

    Args:
        query (_type_, optional): _description_. Defaults to query)ClassGoogleDriveItem(BaseModel.
    """

    name:str = Field(description="Name of Google Drive File")
    owner:str = Field(description="Name of the owner of the file")

def list_google_drive_folder(folder_id: str) -> str:
    """Returns list of items in a Google Drive folder

    Args:
        folder_id (str): the id for the Google Drive folder

    Returns:
        str: the content of the drive folder
    """
    return [{name="abc", owner="reza"}, {name="xyz", owner="ziba"}]

'''

my_llm = ChatOpenAI(temperature=0, model="gpt-4.1-mini")
# my_tools = [search]
my_tools = [TavilySearch()]
# agent = create_agent(model=my_llm, tools=my_tools)
agent = create_agent(model=my_llm, tools=my_tools, response_format=AgentResponse)

print


def main():
    print("Hello from search-agent!")
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="search for 3 job openings for an ai engineer using langchain in the bay area on linkedin and list all their details"
            )
        }
    )

    print(result)


if __name__ == "__main__":
    main()
