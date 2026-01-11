

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from pydantic import BaseModel
import agentops
from typing import List
from tavily import TavilyClient
from scrapegraph_py import Client

import os

output_dir = "./ai-agent-output"
os.makedirs(output_dir, exist_ok=True)

basic_llm = LLM(
    model="ollama/qwen3:0.6b",
    base_url="http://localhost:11434",
    system_prompt="Only return raw JSON output. Do not explain, think, or reflect."
)
search_client = TavilyClient(api_key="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")
scrape_client = Client(api_key="sgai-21e0902a-d581-4a67-b120-6a1b218e13d7")

# ************************************************************************
# Agent A : 

class SuggestedSearchQueries(BaseModel):
    queries: List[str]

search_queries_recommendation_agent = Agent(
    role="Search Queries Recommendation Agent",
    goal="\n".join([
                "To provide a list of suggested search queries to be passed to the search engine.",
                "The queries must be varied and looking for specific items."
            ]),
    backstory="The agent is designed to help in looking for a dataset by providing a list of suggested search queries to be passed to the search engine based on the context provided.",
    llm=basic_llm,
    verbose=True,
)

search_queries_recommendation_task = Task(
   description = "\n".join([
    "Our project is focused on building a high-quality dataset for the domain: {domain_name}.",
    "The goal of this task is to generate a list of {no_keywords} highly relevant and domain-specific keywords or search queries.",
    "These keywords will later be used to retrieve web documents and resources related to the topic from sources like: {websites_list}.",
    "All keywords must be written in {language} and should reflect technical, academic, or practical terminology within the domain.",
    "Avoid general or vague terms; prefer keywords that include precise subtopics, techniques, challenges, terminology, or use-cases.",
    "Each keyword should be suitable for targeting content-rich webpages (such as articles, documentation, datasets, whitepapers, or academic works).",
    "Do not include product names, ecommerce queries, or unrelated commercial terms.",
    "The final list should cover a broad but relevant scope of the domain, offering varied perspectives for data collection.",
    "Output only the list of keywords, one per line, without explanations or formatting."
    ]),

    expected_output="A JSON object containing a list of suggested search queries.",
    output_json=SuggestedSearchQueries,
    output_file=os.path.join(output_dir, "step_1_suggested_search_queries.json"),
    agent=search_queries_recommendation_agent
)

# ************************************************************************************************
# Agent B 

class SignleSearchResult(BaseModel):
    title: str
    url: str
    content: str
    score: float
    search_query: str

class AllSearchResults(BaseModel):
    results: List[SignleSearchResult]

@tool
def search_engine_tool(query: str):
    """Useful for search-based queries. Use this to find current information about any query related pages using a search engine"""
    return search_client.search(query)

search_engine_agent = Agent(
    role="Search Engine Agent",
    goal="To search for Information based on the suggested search query",
    backstory="The agent is designed to help in looking for information by searching for data based on the suggested search queries.",
    llm=basic_llm,
    verbose=True,
    tools=[search_engine_tool],
    allow_delegation=True
)

search_engine_task = Task(
    description="\n".join([
        "The task is to search for information based on the suggested search queries.",
        "You have to collect results from multiple search queries.",
        "Ignore any search results with confidence score less than ({score_th}) .",
        "The search results will be used to build dataset from different websites.",
    ]),
    expected_output="A JSON object containing the search results.",
    output_json=AllSearchResults,
    output_file=os.path.join(output_dir, "step_2_search_results.json"),
    agent=search_engine_agent
)


# ********************************************************************************************************
# Agent C : 

class SingleExtractedProduct(BaseModel):
    page_url: str
    main_Information: str


class AllExtracted(BaseModel):
    Mydata: List[SingleExtractedProduct]


@tool
def web_scraping_tool(page_url: str):
    """
    An AI Tool to help an agent to scrape a web page
    """
    details = scrape_client.smartscraper(
        website_url=page_url,
        user_prompt="Extract the main heading, the page description, and any important information from the website."

    )

    return {
        "page_url": page_url,
        "details": details
    }

scraping_agent = Agent(
    role="Web scraping agent",
    goal="To extract details from any website",
    backstory="The agent is designed to help in looking for required values from any website url. These details will be used to create a Big and correct dataset.",
    llm=basic_llm,
    tools=[web_scraping_tool],
    verbose=True,
    allow_delegation=True
)

scraping_task = Task(
    description="\n".join([
        "You are given a list of website URLs related to the domain of football.",
        "Your task is to extract the following from each URL:",
        "- The main title of the page (usually the main heading or headline)",
        "- A concise summary or key information from the body/content of the page",
        "Output must be a JSON array where each item has two keys: 'page_url' and 'main_Information'.",
        "DO NOT include any explanation, reflection, or commentary.",
        "DO NOT include <think>, <thought>, or internal thoughts.",
        "Only return the clean JSON array.",
        "Process all provided URLs individually and extract meaningful and non-empty content.",
        "Avoid duplicate entries or irrelevant data such as navigation menus or advertisements.",
        "Return at most {top_recommendations_no} results, selecting the most content-rich pages."
    ]),
    expected_output="A JSON array where each element contains: page_url, and main_Information.",
    output_json=AllExtracted,
    output_file=os.path.join(output_dir, "step_3_search_results.json"),
    agent=scraping_agent
)

# ***************************************************************************************************
# Agent D : 

class FormatDataset(BaseModel):
    instruction: str
    response: str


class Dataset(BaseModel):
    data: List[FormatDataset]

procurement_report_author_agent = Agent(
    role="Procurement file Author Agent",
    goal="To generate a professional json file for the procurement data",
    backstory="The agent is designed to assist in generating a professional json file  for the procurement report after looking into a list of information.",
    llm=basic_llm,
    verbose=True,
    allow_delegation=True
)

procurement_report_author_task = Task(
 description="\n".join([
    "Your task is to generate exactly 5 instruction-response pairs for dataset training.",
    "Each pair must be a dictionary with two keys: 'instruction' and 'response'.",
    "Wrap the final output array inside an object with the key 'data'.",
    "The final output must be a JSON object of the form: {'data': [ {...}, {...}, ... ]}.",
    "DO NOT include any explanations, reflections, thoughts, or additional commentary.",
    "Only output the final JSON object, nothing else.",
    "Each instruction should be a clear and specific user prompt.",
    "Each response should be accurate, coherent, and based on the context of the domain.",
    "Avoid duplication. Instructions must cover diverse and relevant subtopics.",
    "The output must be directly usable in machine learning dataset training."
]),


    expected_output="A JSON object with a 'data' field containing exactly 5 instruction-response pairs",
    output_json=Dataset,
    output_file=os.path.join(output_dir, "step_4_procurement_report.json"),
    agent=procurement_report_author_agent,
)




# pour genere 
rankyx_crew = Crew(
    agents=[
        search_queries_recommendation_agent,
        search_engine_agent,
        scraping_agent,
        procurement_report_author_agent,
    ],
    tasks=[
        search_queries_recommendation_task,
        search_engine_task,
        scraping_task,
        procurement_report_author_task,
    ],
    process=Process.sequential,
)

# pour executer 
crew_results = rankyx_crew.kickoff(
    inputs={
        "domain_name": "sport",
        "websites_list": [
    "https://www.fifa.com/",
    "https://www.uefa.com/",
    "https://www.goal.com/",
    "https://www.espn.com/soccer/",
    "https://www.bbc.com/sport/football",
    "https://www.skysports.com/football",
    "https://www.football365.com/",
    "https://www.transfermarkt.com/",
],
        "no_keywords": 5,
        "language": "French",
        "score_th": 0.10,
        "top_recommendations_no": 10
    }
)
