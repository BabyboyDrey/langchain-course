from langchain_tavily import TavilySearch
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from langchain.agents import create_agent
from typing import List


from pydantic import BaseModel, Field
from dotenv import load_dotenv


load_dotenv()


llm = ChatOllama(model="qwen3.5:2b", temperature=0, num_ctx=8192)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke(
        {"messages": HumanMessage(
            content="Search for 3 job ostings for an ai enineer using langchain in Lagos Nigeria on linkedin and list their details.")})
    print(result)


if __name__ == "__main__":
    main()
