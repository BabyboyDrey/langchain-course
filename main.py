from langchain_tavily import TavilySearch
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from langchain.agents import create_agent
from typing import List


from pydantic import BaseModel, Field
from dotenv import load_dotenv


load_dotenv()


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResonse(BaseModel):
    """Schema for agent resonse with answer and sources"""
    answer: str = Field(description="The agents's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer")


llm = ChatOllama(model="qwen3.5:2b", temperature=0, num_ctx=8192)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResonse)


def main():
    result = agent.invoke(
        {"messages": HumanMessage(
            content="Search for 3 job ostings for an ai enineer using langchain in Lagos Nigeria on linkedin and list their details.")})
    print(result)


if __name__ == "__main__":
    main()
