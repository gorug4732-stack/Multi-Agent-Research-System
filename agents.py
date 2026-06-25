from langchain.agents import create_agent  # create AI agents that can use tools
from langchain_mistralai import ChatMistralAI  # use Mistral LLM instead of OpenAI
from langchain_core.prompts import ChatPromptTemplate  # design structured prompts for LLM
from langchain_core.output_parsers import StrOutputParser  # convert LLM output into clean string
from tools import web_search, scrape_url  # import custom tools (search + scraping)
from dotenv import load_dotenv  # load environment variables from .env file


load_dotenv()

#Model Setup
llm = ChatMistralAI(model="mistral-small-2506", temperature=0)

#1st agent 
def build_search_agent():
    return create_agent(
        model= llm,
        tools=[web_search]
    )

#2nd Agent
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )


#chain 
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

#critic_chain 

critic_prompt = ChatPromptTemplate.from_messages([
     ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()