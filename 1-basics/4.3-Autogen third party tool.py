import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.tools import FunctionTool
import os
from dotenv import load_dotenv
from langchain_community.utilities import GoogleSerperAPIWrapper

# Load environment variables
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("Please set the OPENAI_API_KEY environment variable.")


model_client=OpenAIChatCompletionClient(model='gpt-4o',api_key=api_key)

search_api_wrapper = GoogleSerperAPIWrapper(type='news')

def search_web(query: str) -> str:
    '''
    Search the web for the given query and return the results.

    input:str

    output:str

    The search results are returned.
    '''
    return search_api_wrapper.run(query)

search_agent = AssistantAgent(
    name="SearchWebAgent",
    model_client=model_client,
    system_message='You are a helpful assistant that can search the web using search_web tool. Give the result with summary',
    tools=[search_web],
    reflect_on_tool_use=True
)

async def run_serper_tool():
    query = "Who won latest political party in india"
    result = await search_agent.run(task=query)
    print(result)
    print("****"*30)
    print(result.messages[-1].content)

if __name__ == "__main__":
    asyncio.run(run_serper_tool())
    # print(search_web("Who won latest IPL"))




### OUTPUT:
messages=[TextMessage(id='9dadf1ef-a9f5-4cd8-97fa-41b57c94b334', source='user', models_usage=None, metadata={}, 
                      created_at=datetime.datetime(2025, 7, 17, 7, 17, 43, 539947, tzinfo=datetime.timezone.utc), 
                      content='Who won latest political party in india', type='TextMessage'), 
        ToolCallRequestEvent(id='39a5d1d3-52cb-4fd6-80d9-ad46ee954ee4', source='SearchWebAgent', 
                             models_usage=RequestUsage(prompt_tokens=98, completion_tokens=23), metadata={}, 
                             created_at=datetime.datetime(2025, 7, 17, 7, 17, 46, 300348, tzinfo=datetime.timezone.utc), 
                             content=[FunctionCall(id='call_3QJF29PcyolTY3pRPajHLW7D', 
                                                   arguments='{"query":"latest political party election results in India 2023"}', 
                                                   name='search_web')], type='ToolCallRequestEvent'), 
        ToolCallExecutionEvent(id='061ae870-bc01-446a-b535-4613d8825f34', source='SearchWebAgent', models_usage=None, 
                               metadata={}, created_at=datetime.datetime(2025, 7, 17, 7, 17, 47, 865701, tzinfo=datetime.timezone.utc), 
                               content=[FunctionExecutionResult(
                                   content="The Nationalist Congress Party is a political party in India that, in 2023, " \
                                   "split into two factions. It is a prominent party in the western... A new Carnegie survey reveals " \
                                   "the political preferences and issues animating Indian Americans, many of which challenge " \
                                   "conventional electoral wisdom. Voters in more than 60 countries went to the polls in what turned out " \
                                   "to be a difficult year for incumbents and traditional political... " \
                                   "The governing Bharatiya Janata Party (BJP) of Prime Minister Narendra Modi won 240 seats, " \
                                   "falling short of the 272-mark that signifies a majority in the Lok... " \
                                   "The Bharatiya Janata Party (BJP) won the Delhi Assembly elections and will return to power in " \
                                   "the National Capital after 27 years. See results and maps from India's 2024 Lok Sabha elections. " \
                                   "Prime Minister Narendra Modi will serve a third term in office after India's election authority " \
                                   "confirmed the National Democratic Alliance... Vote counting is still underway in India's 2024 Lok Sabha " \
                                   "election. Prime Minister Narendra Modi's Bharatiya Janata Party and its National... " \
                                   "Prime Minister Narendra Modi's Hindu nationalist BJP and allied parties were leading in early election " \
                                   "results, but the opposition was doing... India's Prime Minister Narendra Modi secured a record-tying " \
                                   "third term in India's elections but lost more than 60 seats, a far weaker result than he had hoped...", 
                                   name='search_web', call_id='call_3QJF29PcyolTY3pRPajHLW7D', is_error=False)], 
                                    type='ToolCallExecutionEvent'), 
        TextMessage(id='a465c45c-ddd3-4ac3-af58-e64d63680d45', source='SearchWebAgent', 
                    models_usage=RequestUsage(prompt_tokens=340, completion_tokens=85), metadata={}, 
                    created_at=datetime.datetime(2025, 7, 17, 7, 17, 50, 437026, tzinfo=datetime.timezone.utc), 
                    content='In the latest elections in India, the Bharatiya Janata Party (BJP), led by Prime Minister Narendra Modi, ' \
                    'was successful in securing power. They won the Delhi Assembly elections, marking a significant return to power '
                    'in the National Capital after 27 years. In the upcoming Lok Sabha elections scheduled for 2024, ' \
                    'the BJP is expected to lead, but they recently fell short of achieving a majority in certain contests.', 
                    type='TextMessage')]