# ==========================================
# PROJECT 1 - BLOG GENERATION USING CREWAI
# ==========================================

import uuid
import re
import os
import json
import csv
import pandas as pd
from crewai import Agent, Task, Crew, LLM, Process
from crewai.tools import tool
from crewai_tools import FileWriterTool,FileReadTool,ScrapeWebsiteTool
from ddgs import DDGS
from fastapi import FastAPI
from pydantic import BaseModel,Field
from functools import lru_cache
from crewai.flow.flow import Flow, listen, router, start, or_ , and_

app = FastAPI(
    title="Agentic AI Projects API"
)

class Query(BaseModel):
    input: str

@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo and return titles, links and summaries."""
    try:
        results = DDGS().text(query, max_results=5)

        output = []

        for r in results:
            output.append(
                f"Title: {r['title']}\n"
                f"Link: {r['href']}\n"
                f"Summary: {r['body']}"
            )

        return "\n\n".join(output) if output else "No results found."

    except Exception as e:
        return f"Search failed: {e}"


@app.post("/agent1")
async def agent1(q: Query):

    topic = q.input.strip()

    if not topic:
        return {"output": "Please enter a valid topic."}

    try:
        api_key = os.environ["GEMINI_API_KEY"]

        llm = LLM(
            model="gemini/gemini-3.1-flash-lite-preview",
            api_key=api_key,
            temperature=0.3,
            max_tokens=2000
        )

        file_writer = FileWriterTool()

        # AGENT 1: WEB RESEARCHER
        agent1 = Agent(
            role="Web Researcher",
            goal="Research {topic} using web search and provide accurate information with source links.",
            backstory="You are a careful web researcher who summarizes findings without inventing facts.",
            llm=llm,
            tools=[duckduckgo_search],
            verbose=True,
            allow_delegation=False,
            max_iter=5,
            memory=False
        )

        task1 = Task(
            description=(
                "Research '{topic}' using DuckDuckGo. "
                "Summarize the findings in 3 bullet points with source URLs."
            ),
            expected_output="Three research bullet points with source links.",
            agent=agent1
        )

        # AGENT 2: BLOG WRITER
        agent2 = Agent(
            role="Blog Writer",
            goal="Write an engaging 600-word blog about {topic}.",
            backstory="You are a professional blog writer who creates accurate and engaging articles.",
            llm=llm,
            verbose=True,
            allow_delegation=False,
            max_iter=5,
            memory=False
        )

        task2 = Task(
            description=(
                "Write an approximately 600-word Markdown blog about '{topic}'. "
                "Include a title, introduction, sections and conclusion."
            ),
            expected_output="A complete Markdown blog post.",
            agent=agent2,
            context=[task1]
        )

        # AGENT 3: BLOG EDITOR
        agent3 = Agent(
            role="Blog Editor",
            goal="Edit the blog and save the final version as blog_post.md.",
            backstory="You improve grammar, readability and factual accuracy.",
            llm=llm,
            tools=[file_writer],
            verbose=True,
            allow_delegation=False,
            max_iter=5,
            memory=False
        )

        task3 = Task(
            description=(
                "Edit the blog written by the previous agent. "
                "Verify factual claims using the research. "
                "Improve grammar and readability. "
                "Save the complete final article as blog_post.md "
                "using the File Writer tool. "
                "Return the complete edited blog in Markdown."
            ),
            expected_output="The complete edited blog post in Markdown.",
            agent=agent3,
            context=[task1, task2]
        )

        crew = Crew(
            agents=[agent1, agent2, agent3],
            tasks=[task1, task2, task3],
            process=Process.sequential,
            verbose=True
        )

        result = await crew.kickoff_async(
            inputs={"topic": topic}
        )

        # Retrieve the actual blog content
        blog_content = result.tasks_output[-1].raw

        # Save a copy in Colab
        with open("blog_post.md", "w", encoding="utf-8") as f:
            f.write(blog_content)

        return {"output": blog_content}

    except Exception as e:
        print("Project 1 error:", str(e))
        return {"output": f"Blog generation failed: {str(e)}"}
# ==========================================================
# PROJECT 2 - COMPETITOR ANALYSIS USING HIERARCHICAL CREWAI
# ==========================================================
import json
import re
from urllib.parse import urlparse

from crewai import Agent, Task, Crew, LLM, Process
from crewai.tools import tool
from crewai_tools import FileWriterTool, ScrapeWebsiteTool
from ddgs import DDGS


# ----------------------------------------------------------
# 1. DuckDuckGo Search Tool
# ----------------------------------------------------------

@tool("Project 2 DuckDuckGo Search")
def p2_duckduckgo_search(query: str) -> str:
    """Search DuckDuckGo for competitor news and market trends."""

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))

        if not results:
            return "No search results found."

        formatted_results = []

        for result in results:
            formatted_results.append(
                f"Title: {result.get('title', '')}\n"
                f"URL: {result.get('href', '')}\n"
                f"Summary: {result.get('body', '')}"
            )

        return "\n\n".join(formatted_results)

    except Exception as error:
        return f"DuckDuckGo search failed: {error}"


# ----------------------------------------------------------
# 2. FastAPI POST Endpoint
# ----------------------------------------------------------

@app.post("/agent2")
async def agent2(q: Query):

    try:

        # Get Gemini API key
        api_key = os.environ.get("GEMINI_API_KEY")

        if not api_key:
            return {"output": "GEMINI_API_KEY is not configured."}

        # --------------------------------------------------
        # 3. Parse Dynamic Competitor URLs
        # --------------------------------------------------

        raw_input = q.input.strip()

        if not raw_input:
            return {"output": "Please provide competitor website URLs."}

        competitor_urls = []

        # Accept JSON array or JSON object
        try:
            parsed = json.loads(raw_input)

            if isinstance(parsed, list):
                competitor_urls = [
                    str(url).strip()
                    for url in parsed
                    if str(url).strip()
                ]

            elif isinstance(parsed, dict) and "urls" in parsed:
                competitor_urls = [
                    str(url).strip()
                    for url in parsed["urls"]
                    if str(url).strip()
                ]

            elif isinstance(parsed, str):
                competitor_urls = [
                    url.strip()
                    for url in re.split(r"[,\n]+", parsed)
                    if url.strip()
                ]

        except json.JSONDecodeError:

            # Accept comma-separated or newline-separated URLs
            competitor_urls = [
                url.strip()
                for url in re.split(r"[,\n]+", raw_input)
                if url.strip()
            ]

        # --------------------------------------------------
        # 4. Validate and Format URLs
        # --------------------------------------------------

        cleaned_urls = []

        for url in competitor_urls:

            if not url.startswith(("http://", "https://")):
                url = "https://" + url

            parsed_url = urlparse(url)

            if parsed_url.scheme in ("http", "https") and parsed_url.hostname:
                cleaned_urls.append(url)

        # Remove duplicate URLs
        cleaned_urls = list(dict.fromkeys(cleaned_urls))

        if len(cleaned_urls) < 2:
            return {
                "output": "Please provide at least two valid competitor URLs."
            }

        # Prepare competitor details
        competitor_details = "\n".join(
            f"{i}. {url} (domain: {urlparse(url).hostname})"
            for i, url in enumerate(cleaned_urls, start=1)
        )

        # --------------------------------------------------
        # 5. Initialize Gemini LLM
        # --------------------------------------------------

        llm = LLM(
            model="gemini/gemini-3.1-flash-lite-preview",
            api_key=api_key,
            temperature=0.3,
            max_tokens=4000
        )

        # --------------------------------------------------
        # 6. Initialize Tools
        # --------------------------------------------------

        scrape_tool = ScrapeWebsiteTool()
        file_writer = FileWriterTool()

        # --------------------------------------------------
        # 7. Manager Agent
        # --------------------------------------------------

        manager = Agent(
            role="Competitor Analysis Manager",

            goal=(
                "Coordinate the competitor research team, delegate "
                "research to specialists, review their findings, and "
                "ensure a comprehensive competitor analysis report."
            ),

            backstory=(
                "You are an experienced market research manager. "
                "You coordinate website analysis, pricing research, "
                "and competitor news research. You ensure the final "
                "analysis is evidence-based and useful for business decisions."
            ),

            llm=llm,
            verbose=True,
            allow_delegation=True
        )

        # --------------------------------------------------
        # 8. Website Research Agent
        # --------------------------------------------------

        site_scraper = Agent(
            role="Competitor Website Researcher",

            goal=(
                "Examine the provided competitor websites and identify "
                "their products, services, features, target customers, "
                "and value propositions."
            ),

            backstory=(
                "You are a website research specialist. You carefully "
                "examine competitor websites and extract relevant "
                "business information without making unsupported assumptions."
            ),

            llm=llm,
            tools=[scrape_tool],
            verbose=True,
            allow_delegation=False
        )

        # --------------------------------------------------
        # 9. Pricing Analyst Agent
        # --------------------------------------------------

        pricing_analyst = Agent(
            role="Competitor Pricing Analyst",

            goal=(
                "Analyze competitor pricing, subscription plans, "
                "pricing structures, and differences between offerings."
            ),

            backstory=(
                "You are a pricing analyst who compares competitor plans "
                "and identifies pricing advantages, limitations, and "
                "positioning. You clearly distinguish published prices "
                "from unavailable information."
            ),

            llm=llm,
            tools=[scrape_tool],
            verbose=True,
            allow_delegation=False
        )

        # --------------------------------------------------
        # 10. News Analyst Agent
        # --------------------------------------------------

        news_analyst = Agent(
            role="Competitor News Analyst",

            goal=(
                "Find recent competitor announcements, product launches, "
                "business developments, and market updates."
            ),

            backstory=(
                "You are a market intelligence analyst. You research "
                "competitor news and summarize meaningful developments "
                "with source links and dates whenever available."
            ),

            llm=llm,
            tools=[p2_duckduckgo_search],
            verbose=True,
            allow_delegation=False
        )

        # --------------------------------------------------
        # 11. Strategy Analyst Agent
        # --------------------------------------------------

        strategist = Agent(
            role="Competitive Strategy Analyst",

            goal=(
                "Combine website, pricing, and news research into a "
                "comparative analysis and SWOT table for the competitors."
            ),

            backstory=(
                "You are a business strategist who evaluates competitive "
                "positioning. You identify strengths, weaknesses, "
                "opportunities, and threats using the research provided."
            ),

            llm=llm,
            verbose=True,
            allow_delegation=False
        )

        # --------------------------------------------------
        # 12. Website Research Task
        # --------------------------------------------------

        website_task = Task(
            description=(
                "Research the following competitor websites:\n"
                f"{competitor_details}\n\n"

                "For each competitor, use the website scraping tool to "
                "inspect the provided URL. Identify:\n"

                "1. Company and product overview\n"
                "2. Main products and services\n"
                "3. Important features\n"
                "4. Target customers\n"
                "5. Unique value proposition\n\n"

                "Clearly identify each competitor. Include the website URL "
                "and avoid unsupported claims. If a website cannot be "
                "accessed, mention that the information could not be retrieved."
            ),

            expected_output=(
                "A structured comparison of the competitors' products, "
                "features, target customers, and value propositions."
            ),

            agent=site_scraper
        )

        # --------------------------------------------------
        # 13. Pricing Analysis Task
        # --------------------------------------------------

        pricing_task = Task(
            description=(
                "Analyze pricing information for these competitors:\n"
                f"{competitor_details}\n\n"

                "Investigate available plans, subscription prices, "
                "pricing models, and differences between plans.\n\n"

                "For each competitor, report:\n"
                "1. Available plans\n"
                "2. Published prices and currency, if available\n"
                "3. Features included in each plan\n"
                "4. Important pricing differences\n\n"

                "Do not invent prices. If pricing is unavailable or "
                "requires contacting sales, explicitly mention that."
            ),

            expected_output=(
                "A competitor pricing comparison with plans, published "
                "prices, pricing models, and source URLs."
            ),

            agent=pricing_analyst
        )

        # --------------------------------------------------
        # 14. Competitor News Research Task
        # --------------------------------------------------

        news_task = Task(
            description=(
                "Research recent news and announcements about:\n"
                f"{competitor_details}\n\n"

                "Use DuckDuckGo Search to find recent product launches, "
                "business announcements, partnerships, and market developments.\n\n"

                "Summarize important developments for each competitor. "
                "Include source links and dates where available. "
                "Distinguish verified information from uncertain information."
            ),

            expected_output=(
                "A competitor news summary containing relevant "
                "developments, dates, and source links."
            ),

            agent=news_analyst
        )

        # --------------------------------------------------
        # 15. Competitive Strategy Task
        # --------------------------------------------------

        strategy_task = Task(
            description=(
                "Using the website research, pricing analysis, and news "
                "research, prepare a competitive analysis of:\n"
                f"{competitor_details}\n\n"

                "Include:\n"
                "1. Executive summary\n"
                "2. Competitor comparison table\n"
                "3. SWOT analysis for each competitor\n"
                "4. Key competitive differences\n"
                "5. Strategic opportunities and recommendations\n"
                "6. Research sources\n\n"

                "The SWOT analysis must distinguish:\n"
                "- Strengths: internal advantages\n"
                "- Weaknesses: internal limitations\n"
                "- Opportunities: external possibilities for growth\n"
                "- Threats: external risks\n\n"

                "Base conclusions on available research. Do not invent "
                "facts, prices, or competitor capabilities."
            ),

            expected_output=(
                "A comprehensive competitor analysis in Markdown format, "
                "including comparison tables, SWOT analyses, recommendations, "
                "and source links."
            ),

            agent=strategist,

            context=[
                website_task,
                pricing_task,
                news_task
            ]
        )

        # --------------------------------------------------
        # 16. Save Report Task
        # --------------------------------------------------

        save_report_task = Task(
            description=(
                "Take the completed competitor analysis from the previous task. "
                "Preserve the executive summary, comparison tables, SWOT "
                "analyses, recommendations, and sources.\n\n"

                "Use the File Writer tool to save the complete report as "
                "'report.md'. Ensure the file contains the actual report."
            ),

            expected_output=(
                "The completed competitor analysis report saved as report.md."
            ),

            agent=strategist,

            context=[strategy_task],

            tools=[file_writer]
        )

        # --------------------------------------------------
        # 17. Create Hierarchical Crew
        # --------------------------------------------------

        competitor_crew = Crew(

            agents=[
                site_scraper,
                pricing_analyst,
                news_analyst,
                strategist
            ],

            tasks=[
                website_task,
                pricing_task,
                news_task,
                strategy_task,
                save_report_task
            ],

            process=Process.hierarchical,

            manager_agent=manager,

            verbose=True,

            memory=False
        )

        # --------------------------------------------------
        # 18. Execute Crew
        # --------------------------------------------------

        result = await competitor_crew.kickoff_async(
            inputs={
                "competitors": competitor_details
            }
        )

        # Retrieve final report
        with open("report.md", "r", encoding="utf-8") as f:
            report_content = f.read()

        # Save report manually as a backup
        with open("report.md", "w", encoding="utf-8") as f:
            f.write(report_content)

        return {
            "output": report_content
        }

    except Exception as error:

        print("Project 2 error:", repr(error))

        return {
            "output": f"Competitor analysis failed: {str(error)}"
        }


# ==========================================================
# END OF PROJECT 2
# ==========================================================
# ==========================================================
# PROJECT 3 - MEETING NOTES CREW (PARALLEL TASKS)
# ==========================================================

from crewai import Agent, Task, Crew, LLM, Process
from crewai_tools import FileReadTool, FileWriterTool


@app.post("/agent3", summary="Meeting Notes Crew")
async def agent3(q: Query):

    try:

        # --------------------------------------------------
        # 1. Receive Meeting Transcript
        # --------------------------------------------------

        transcript = q.input.strip()

        if not transcript:
            return {
                "output": "Please provide a meeting transcript."
            }

        # Save the dynamically provided transcript
        with open("transcript.txt", "w", encoding="utf-8") as f:
            f.write(transcript)

        # --------------------------------------------------
        # 2. Configure Gemini LLM
        # --------------------------------------------------

        api_key = os.environ.get("GEMINI_API_KEY")

        if not api_key:
            return {
                "output": "GEMINI_API_KEY is not configured."
            }

        llm = LLM(
            model="gemini/gemini-3.1-flash-lite-preview",
            api_key=api_key,
            temperature=0.3,
            max_tokens=2000
        )

        # --------------------------------------------------
        # 3. Initialize File Tools
        # --------------------------------------------------

        file_writer = FileWriterTool()

        # --------------------------------------------------
        # 4. Create Separate Analyst Agents
        # --------------------------------------------------

        def make_analyst(name, goal):

            return Agent(
                role=f"Meeting Analyst ({name})",

                goal=goal,

                backstory=(
                    "You are an expert meeting analyst. "
                    "You read transcripts carefully and never "
                    "invent information that was not discussed."
                ),

                llm=llm,

                tools=[
                    FileReadTool(file_path="transcript.txt")
                ],

                verbose=True,
                allow_delegation=False,
                max_iter=5,
                memory=False
            )

        # --------------------------------------------------
        # 5. Create Three Analyst Agents
        # --------------------------------------------------

        summarizer = make_analyst(
            "Summary",
            "Write a clear 5-line summary of the meeting transcript."
        )

        action_finder = make_analyst(
            "Actions",
            "Find every action item with its owner and due date."
        )

        decision_logger = make_analyst(
            "Decisions",
            "List every final decision made in the meeting."
        )

        # --------------------------------------------------
        # 6. Create Formatter Agent
        # --------------------------------------------------

        formatter = Agent(

            role="Notes Formatter",

            goal=(
                "Combine the summary, action items, and decisions "
                "into one clean meeting notes document and save "
                "it as notes.md."
            ),

            backstory=(
                "You are a professional document formatter. "
                "You organize outputs from different analysts "
                "into a clean Markdown document and save it "
                "using the File Writer tool."
            ),

            llm=llm,

            tools=[file_writer],

            verbose=True,
            allow_delegation=False,
            max_iter=5,
            memory=False
        )

        # --------------------------------------------------
        # 7. Task 1 - Meeting Summary
        # --------------------------------------------------

        task_summary = Task(

            description=(
                "Use the File Read tool to read the meeting transcript. "
                "Write a summary of the meeting in exactly 5 short lines. "
                "Cover the main topics discussed. Do not add information "
                "that is not in the transcript."
            ),

            expected_output="A 5-line summary of the meeting.",

            agent=summarizer,

            async_execution=True
        )

        # --------------------------------------------------
        # 8. Task 2 - Action Items
        # --------------------------------------------------

        task_actions = Task(

            description=(
                "Use the File Read tool to read the meeting transcript. "
                "Find every action item. For each one, give the task, "
                "the owner, and the due date.\n\n"

                "Present them as a Markdown table with columns:\n"
                "Task | Owner | Due Date.\n\n"

                "Write 'Not specified' if the owner or date is missing."
            ),

            expected_output=(
                "A Markdown table of action items with owner and due date."
            ),

            agent=action_finder,

            async_execution=True
        )

        # --------------------------------------------------
        # 9. Task 3 - Decision Logger
        # --------------------------------------------------

        task_decisions = Task(

            description=(
                "Use the File Read tool to read the meeting transcript. "
                "List every final decision made in the meeting. "
                "Present them as a numbered list. Include only decisions "
                "that were clearly agreed, not ideas that were only discussed."
            ),

            expected_output=(
                "A numbered list of decisions made in the meeting."
            ),

            agent=decision_logger,

            async_execution=True
        )

        # --------------------------------------------------
        # 10. Task 4 - Format Final Meeting Notes
        # --------------------------------------------------

        task_format = Task(

            description=(
                "Combine the outputs of the previous three tasks into "
                "one meeting notes document in Markdown.\n\n"

                "Use this structure:\n"

                "# Meeting Notes\n"
                "## Summary\n"
                "## Action Items\n"
                "## Decisions\n\n"

                "Keep the summary to exactly 5 short lines. "
                "Include all action items with their owners and due dates. "
                "Include all final decisions.\n\n"

                "Use the File Writer tool to save the complete document "
                "to a file named 'notes.md'. Ensure the file contains "
                "the actual meeting notes, not just a description."
            ),

            expected_output=(
                "The complete meeting notes in Markdown, saved to notes.md."
            ),

            agent=formatter,

            context=[
                task_summary,
                task_actions,
                task_decisions
            ]
        )

        # --------------------------------------------------
        # 11. Create Crew
        # --------------------------------------------------

        meeting_crew = Crew(

            agents=[
                summarizer,
                action_finder,
                decision_logger,
                formatter
            ],

            tasks=[
                task_summary,
                task_actions,
                task_decisions,
                task_format
            ],

            process=Process.sequential,

            verbose=True,

            memory=False
        )

        # --------------------------------------------------
        # 12. Execute Crew
        # --------------------------------------------------

        result = await meeting_crew.kickoff_async()

        # --------------------------------------------------
        # 13. Retrieve Actual Meeting Notes
        # --------------------------------------------------

        if os.path.exists("notes.md"):

            with open("notes.md", "r", encoding="utf-8") as f:
                notes_content = f.read()

        else:

            notes_content = result.raw

            with open("notes.md", "w", encoding="utf-8") as f:
                f.write(notes_content)

        # --------------------------------------------------
        # 14. Return JSON Response
        # --------------------------------------------------

        return {
            "output": notes_content
        }

    except Exception as error:

        print("Project 3 error:", repr(error))

        return {
            "output": f"Meeting notes generation failed: {str(error)}"
        }


# ==========================================================
# END OF PROJECT 3
# ==========================================================
# ==========================================================
# PROJECT 4 - DATA REPORT CREW (STRUCTURED OUTPUT)
# ==========================================================

class SalesStats(BaseModel):
    total_revenue: float = Field(description="Total revenue")
    total_units: int = Field(description="Total units sold")
    num_orders: int = Field(description="Number of orders")
    avg_order_value: float = Field(description="Average order value")
    best_product: str
    best_product_revenue: float
    worst_product: str
    worst_product_revenue: float
    best_region: str
    best_region_revenue: float
    best_month: str
    best_month_revenue: float


@tool("Sales CSV Stats")
def sales_csv_stats(file_path: str = "sales.csv") -> str:
    """Calculate exact sales statistics using pandas."""

    try:
        df = pd.read_csv(file_path)

        df["revenue"] = df["units"] * df["unit_price"]
        df["month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")

        by_product = df.groupby("product")["revenue"].sum()
        by_region = df.groupby("region")["revenue"].sum()
        by_month = df.groupby("month")["revenue"].sum()

        stats = {
            "total_revenue": float(df["revenue"].sum()),
            "total_units": int(df["units"].sum()),
            "num_orders": int(len(df)),
            "avg_order_value": round(float(df["revenue"].mean()), 2),
            "best_product": str(by_product.idxmax()),
            "best_product_revenue": float(by_product.max()),
            "worst_product": str(by_product.idxmin()),
            "worst_product_revenue": float(by_product.min()),
            "best_region": str(by_region.idxmax()),
            "best_region_revenue": float(by_region.max()),
            "best_month": str(by_month.idxmax()),
            "best_month_revenue": float(by_month.max())
        }

        return json.dumps(stats, indent=2)

    except Exception as e:
        return f"Stats calculation failed: {e}"


@app.post("/agent4")
async def agent4(q: Query):

    try:
        # --------------------------------------------------
        # 1. Read CSV data from API input
        # --------------------------------------------------

        from io import StringIO

        csv_data = q.input.strip()

        df = pd.read_csv(StringIO(csv_data))

        required_columns = [
            "date", "product", "region", "units", "unit_price"
        ]

        if not all(col in df.columns for col in required_columns):
            return {
                "output": "Invalid CSV. Required columns: date, product, region, units, unit_price"
            }

        df.to_csv("sales.csv", index=False)

        # --------------------------------------------------
        # 2. Initialize LLM
        # --------------------------------------------------

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            return {"output": "GEMINI_API_KEY is missing."}

        llm = LLM(
            model="gemini/gemini-3.1-flash-lite-preview",
            api_key=api_key,
            temperature=0.2,
            max_tokens=2000
        )

        file_reader = FileReadTool(file_path="sales.csv")
        file_writer = FileWriterTool()

        # --------------------------------------------------
        # 3. Agents
        # --------------------------------------------------

        analyst = Agent(
            role="Data Analyst",
            goal="Analyze sales data and produce exact statistics.",
            backstory=(
                "You are a careful data analyst. Always use the "
                "Sales CSV Stats tool for exact calculations."
            ),
            llm=llm,
            tools=[file_reader, sales_csv_stats],
            verbose=True,
            allow_delegation=False,
            max_iter=5,
            memory=False
        )

        writer = Agent(
            role="Insight Writer",
            goal="Write the top 3 business findings.",
            backstory=(
                "You explain sales data in simple words. "
                "Never invent figures."
            ),
            llm=llm,
            verbose=True,
            allow_delegation=False,
            max_iter=5,
            memory=False
        )

        reviewer = Agent(
            role="Report Reviewer",
            goal="Review the findings and save the final report.",
            backstory=(
                "You carefully verify every number against the "
                "original statistics and save the final report."
            ),
            llm=llm,
            tools=[file_writer],
            verbose=True,
            allow_delegation=False,
            max_iter=5,
            memory=False
        )

        # --------------------------------------------------
        # 4. Tasks
        # --------------------------------------------------

        task1 = Task(
            description=(
                "Analyze sales.csv using the Sales CSV Stats tool. "
                "Use its exact statistics to fill every field of "
                "the SalesStats structured output. Do not estimate."
            ),
            expected_output="A structured SalesStats object.",
            agent=analyst,
            output_pydantic=SalesStats
        )

        task2 = Task(
            description=(
                "Using the statistics from Task 1, write the top "
                "3 business findings. Include a short heading, "
                "explanation and exact supporting numbers."
            ),
            expected_output="Three numbered business findings.",
            agent=writer,
            context=[task1]
        )

        task3 = Task(
            description=(
                "Review the findings from Task 2 against the "
                "statistics from Task 1. Correct any mistakes. "
                "Create a Markdown report with the following structure:\n"
                "# Sales Report\n"
                "## Key Statistics\n"
                "## Top 3 Findings\n\n"
                "Save the complete report as report.md using "
                "the File Writer tool."
            ),
            expected_output=(
                "A complete reviewed Markdown sales report "
                "saved in report.md."
            ),
            agent=reviewer,
            context=[task1, task2]
        )

        # --------------------------------------------------
        # 5. Crew
        # --------------------------------------------------

        crew = Crew(
            agents=[analyst, writer, reviewer],
            tasks=[task1, task2, task3],
            process=Process.sequential,
            verbose=True
        )

        result = await crew.kickoff_async()

        # --------------------------------------------------
        # 6. Return actual report
        # --------------------------------------------------

        with open("report.md", "r", encoding="utf-8") as f:
            report_content = f.read()

        return {
            "output": report_content
        }

    except Exception as e:
        return {
            "output": f"Data Report Crew failed: {str(e)}"
        }
# ==========================================================
# PROJECT 5 - CUSTOMER SUPPORT FLOW (ROUTER)
# ==========================================================

CATEGORIES = ["billing", "account_access", "technical", "feature", "other"]


# ----------------------------------------------------------
# Initialize LLM
# ----------------------------------------------------------

@lru_cache(maxsize=1)
def get_support_llm():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    return LLM(
        model="gemini/gemini-3.1-flash-lite-preview",
        api_key=api_key,
        temperature=0.2,
        max_tokens=1000
    )


# ----------------------------------------------------------
# Ticket State
# ----------------------------------------------------------

class TicketState(BaseModel):
    ticket_id: str = ""
    customer: str = ""
    message: str = ""
    category: str = ""
    priority: str = ""
    team: str = ""
    resolution: str = ""


# ----------------------------------------------------------
# Customer Support Flow
# ----------------------------------------------------------

class SupportFlow(Flow[TicketState]):

    @start()
    def receive_ticket(self):
        self.state.ticket_id = (
            f"TCK-{uuid.uuid4().hex[:6].upper()}"
        )

        print(
            f"\n[receive_ticket] {self.state.ticket_id} "
            f"from {self.state.customer}: {self.state.message}"
        )

    # Step 2: Categorize ticket
    @listen(receive_ticket)
    def categorize_ticket(self):

        prompt = (
            "Classify this customer support ticket into exactly "
            "ONE category: billing, account_access, technical, "
            "feature, other.\n"
            "Reply with only the category word.\n\n"
            f"Ticket: {self.state.message}"
        )

        answer = get_support_llm().call(prompt).strip().lower()

        self.state.category = next(
            (c for c in CATEGORIES if c in answer),
            "other"
        )

        print(
            f"[categorize_ticket] category = {self.state.category}"
        )

    # Step 3: Router
    @router(categorize_ticket)
    def route_by_category(self):

        if self.state.category == "billing":
            return "billing"

        if self.state.category == "account_access":
            return "account_access"

        return "other"

    # Step 4: Branches

    @listen("billing")
    def handle_billing(self):
        self.state.priority = "high"
        self.state.team = "Billing Team"

        print("[handle_billing] priority = high")

    @listen("account_access")
    def handle_access(self):
        self.state.priority = "high"
        self.state.team = "Account Security Team"

        print("[handle_access] priority = high")

    @listen("other")
    def handle_other(self):

        if self.state.category == "technical":
            self.state.priority = "medium"
            self.state.team = "Technical Support"

        elif self.state.category == "feature":
            self.state.priority = "low"
            self.state.team = "Product Team"

        else:
            self.state.priority = "low"
            self.state.team = "General Support"

        print(
            f"[handle_other] priority = {self.state.priority}"
        )

    # Step 5: Resolve ticket
    @listen(or_(handle_billing, handle_access, handle_other))
    def resolve_ticket(self):

        prompt = (
            "You are a customer support agent. Write a short, "
            "polite reply (3 to 4 sentences) to this customer ticket.\n"
            f"Category: {self.state.category}\n"
            f"Priority: {self.state.priority}\n"
            f"Assigned team: {self.state.team}\n"
            f"Customer message: {self.state.message}\n\n"
            "Do not promise specific refund amounts or exact dates. "
            "Mention that the assigned team will follow up."
        )

        self.state.resolution = (
            get_support_llm().call(prompt).strip()
        )

        print("[resolve_ticket] reply written")

        return self.state.resolution

def parse_customer_input(user_input):
    customer = "Customer"
    message = user_input.strip()

    # Handle JSON input
    if message.startswith("{"):
        try:
            ticket_data = json.loads(message)
            customer = ticket_data.get("customer", "Customer")
            message = ticket_data.get("message", "")
            return customer, message

        except json.JSONDecodeError:
            raise ValueError("Invalid JSON input.")

    # Handle plain text input
    customer_match = re.search(
        r"Customer:\s*([^\r\n]+)",
        message,
        re.IGNORECASE
    )

    message_match = re.search(
        r"Message:\s*(.*)",
        message,
        re.IGNORECASE | re.DOTALL
    )

    if customer_match:
        customer = customer_match.group(1).strip()

    if message_match:
        message = message_match.group(1).strip()

    return customer, message
# ----------------------------------------------------------
# API Endpoint - Agent 5
# ----------------------------------------------------------

@app.post("/agent5", summary="Customer Support Flow")
async def agent5(q: Query):

    try:
        customer, message = parse_customer_input(q.input)

        if not message:
            return {"output": "Please provide a customer message."}

        flow = SupportFlow()

        await flow.kickoff_async(
            inputs={
                "customer": customer,
                "message": message
            }
        )

        return {
            "output": {
                "ticket_id": flow.state.ticket_id,
                "customer": flow.state.customer,
                "message": flow.state.message,
                "category": flow.state.category,
                "priority": flow.state.priority,
                "team": flow.state.team,
                "resolution": flow.state.resolution
            }
        }

    except Exception as e:
        return {
            "output": f"Customer Support Flow failed: {str(e)}"
        }
# end of project 5
# ==========================================================
# PROJECT 6 - RESUME SCREENING FLOW (ROUTER + CREW)
# ==========================================================

# ----------------------------------------------------------
# Initialize Gemini LLM
# ----------------------------------------------------------

@lru_cache(maxsize=1)
def get_resume_llm():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    return LLM(
        model="gemini/gemini-3.1-flash-lite-preview",
        api_key=api_key,
        temperature=0.2,
        max_tokens=1500
    )


# ----------------------------------------------------------
# Flow State
# ----------------------------------------------------------

class ResumeState(BaseModel):

    file_path: str = ""
    job_description: str = ""

    candidate: str = ""
    resume_text: str = ""

    score: int = 0
    decision: str = ""

    summary: str = ""
    rejection_email: str = ""


# ----------------------------------------------------------
# Resume Screening Flow
# ----------------------------------------------------------

class ResumeFlow(Flow[ResumeState]):

    # Step 1: Load Resume
    @start()
    def load_resumes(self):

        path = self.state.file_path

        self.state.candidate = (
            os.path.splitext(os.path.basename(path))[0]
            .replace("_", " ")
        )

        if path.lower().endswith(".pdf"):

            from pypdf import PdfReader

            reader = PdfReader(path)

            self.state.resume_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        else:

            self.state.resume_text = FileReadTool(
                file_path=path
            ).run()

        print(f"\n[load_resumes] {self.state.candidate}")

    # Step 2: Score Resume
    @listen(load_resumes)
    def score_resume(self):

        prompt = (
            "Score how well this resume matches the job description, "
            "from 0 (no match) to 10 (perfect match).\n"
            "Reply with only a single whole number.\n\n"
            f"JOB DESCRIPTION:\n{self.state.job_description}\n\n"
            f"RESUME:\n{self.state.resume_text}"
        )

        answer = get_resume_llm().call(prompt)

        match = re.search(r"\d+", str(answer))

        score = int(match.group()) if match else 0

        self.state.score = max(0, min(10, score))

        print(
            f"[score_resume] score = {self.state.score}/10"
        )

    # Step 3: Router
    @router(score_resume)
    def check_score(self):

        if self.state.score >= 7:

            self.state.decision = "shortlist"

            return "shortlist"

        self.state.decision = "reject"

        return "reject"

    # Step 4A: Shortlisted Candidate -> Summary Crew
    @listen("shortlist")
    async def summarize_candidate(self):

        llm = get_resume_llm()

        summary_agent = Agent(
            role="Resume Summarizer",

            goal=(
                "Summarize a candidate's strengths and gaps "
                "for the given job."
            ),

            backstory=(
                "You are an experienced recruiter. You compare "
                "a resume with a job description and report "
                "only what is actually in the resume."
            ),

            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False
        )

        summary_task = Task(
            description=(
                "Compare this resume with the job description.\n\n"

                "JOB DESCRIPTION:\n"
                f"{self.state.job_description}\n\n"

                "RESUME:\n"
                f"{self.state.resume_text}\n\n"

                "Write exactly two short lines:\n"
                "Strengths: ...\n"
                "Gaps: ...\n"

                "Do not invent anything that is not in the resume."
            ),

            expected_output=(
                "Two lines: Strengths and Gaps."
            ),

            agent=summary_agent
        )

        summary_crew = Crew(
            agents=[summary_agent],
            tasks=[summary_task],
            process=Process.sequential,
            verbose=False
        )

        result = await summary_crew.kickoff_async()

        self.state.summary = result.raw.strip()

        print("[summarize_candidate] summary written")

    # Step 4B: Rejected Candidate -> Rejection Email
    @listen("reject")
    def draft_rejection(self):

        prompt = (
            "Write a short, polite, encouraging rejection email "
            "(4 to 5 sentences) to a job applicant named "
            f"{self.state.candidate} for the following role:\n\n"
            f"{self.state.job_description}\n\n"
            "Do not give reasons that are not generic. "
            "Sign it 'HR Team'."
        )

        self.state.rejection_email = str(
            get_resume_llm().call(prompt)
        ).strip()

        print("[draft_rejection] email drafted")

    # Step 5: Save Results
    @listen(or_(summarize_candidate, draft_rejection))
    def save_results(self):

        file_exists = os.path.exists("results.csv")

        with open(
            "results.csv",
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.writer(f)

            if not file_exists:

                writer.writerow([
                    "candidate",
                    "score",
                    "decision",
                    "summary",
                    "rejection_email"
                ])

            writer.writerow([
                self.state.candidate,
                self.state.score,
                self.state.decision,
                self.state.summary,
                self.state.rejection_email
            ])

        print("[save_results] row added to results.csv")


# ----------------------------------------------------------
# API Endpoint - Agent 6
# ----------------------------------------------------------

@app.post("/agent6", summary="Resume Screening Flow")
async def agent6(q: Query):

    try:

        if not os.getenv("GEMINI_API_KEY"):

            return {
                "output": "GEMINI_API_KEY is not configured."
            }

        raw_input = q.input.strip()

        if not raw_input:

            return {
                "output": "Please provide a job description and resumes."
            }

        try:

            payload = json.loads(raw_input)

        except json.JSONDecodeError:

            return {
                "output": (
                    "Invalid JSON input. Provide job_description "
                    "and resumes as a JSON object."
                )
            }

        job_description = str(
            payload.get("job_description", "")
        ).strip()

        resumes_input = payload.get("resumes", {})

        if not job_description:

            return {
                "output": "Please provide a job description."
            }

        # Accept dictionary or list of resume objects

        if isinstance(resumes_input, dict):

            resume_items = list(resumes_input.items())

        elif isinstance(resumes_input, list):

            resume_items = []

            for index, item in enumerate(
                resumes_input,
                start=1
            ):

                if not isinstance(item, dict):

                    return {
                        "output": (
                            "Each resume list item must be a JSON object."
                        )
                    }

                filename = item.get(
                    "filename",
                    f"Candidate_{index}.txt"
                )

                resume_text = item.get("text", "")

                resume_items.append(
                    (filename, resume_text)
                )

        else:

            return {
                "output": "The resumes field must be an object or a list."
            }

        if not resume_items:

            return {
                "output": "Please provide at least one resume."
            }

        # Start fresh results file for every API request

        results_file = "results.csv"

        if os.path.exists(results_file):

            os.remove(results_file)

        os.makedirs("resumes", exist_ok=True)

        results = []

        # Process each resume

        for index, (filename, resume_text) in enumerate(
            resume_items,
            start=1
        ):

            filename = os.path.basename(
                str(filename).strip()
            )

            resume_text = str(resume_text).strip()

            if not filename or not resume_text:

                continue

            if not filename.lower().endswith(".txt"):

                filename = (
                    os.path.splitext(filename)[0] + ".txt"
                )

            safe_filename = f"{index}_{filename}"

            file_path = os.path.join(
                "resumes",
                safe_filename
            )

            with open(
                file_path,
                "w",
                encoding="utf-8"
            ) as file:

                file.write(resume_text)

            # Run Resume Screening Flow

            flow = ResumeFlow()

            await flow.kickoff_async(
                inputs={
                    "file_path": file_path,
                    "job_description": job_description
                }
            )

            results.append({

                "candidate": flow.state.candidate,

                "score": flow.state.score,

                "decision": flow.state.decision,

                "summary": flow.state.summary,

                "rejection_email": flow.state.rejection_email

            })

        if not results:

            return {
                "output": "No valid resume text was provided."
            }

        return {

            "output": {

                "job_description": job_description,

                "total_candidates": len(results),

                "shortlisted": sum(
                    r["decision"] == "shortlist"
                    for r in results
                ),

                "rejected": sum(
                    r["decision"] == "reject"
                    for r in results
                ),

                "results": results,

                "csv_file": results_file

            }

        }

    except Exception as e:

        print("Project 6 error:", repr(e))

        return {
            "output": f"Resume screening failed: {str(e)}"
        }


# ==========================================================
# END OF PROJECT 6
# ==========================================================
# ============================================================
# PROJECT 7 - BUG TRIAGE FLOW (FLOW + CREWS + ROUTER)
# ============================================================

ISSUE_TYPES = ["bug", "feature", "question"]

DEFAULT_DOCS_URL = (
    "https://requests.readthedocs.io/en/latest/user/quickstart/"
)


# ------------------------------------------------------------
# LLM
# ------------------------------------------------------------

@lru_cache(maxsize=1)
def get_bug_triage_llm():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    return LLM(
        model="gemini/gemini-3.1-flash-lite-preview",
        api_key=api_key,
        temperature=0.2,
        max_tokens=1500,
    )


# ------------------------------------------------------------
# FLOW STATE
# ------------------------------------------------------------

class IssueState(BaseModel):

    issue_id: str = ""
    title: str = ""
    body: str = ""
    issue_type: str = ""
    reply: str = ""
    labels: list[str] = Field(default_factory=list)


# ------------------------------------------------------------
# API ENDPOINT
# ------------------------------------------------------------

@app.post("/agent7", summary="Bug Triage Flow")
async def agent7(q: Query):

    try:

        # Accept JSON input
        try:
            data = json.loads(q.input)
        except json.JSONDecodeError:
            return {
                "output": "Invalid input. Provide title and body as JSON."
            }

        title = data.get("title", "").strip()
        body = data.get("body", "").strip()

        docs_url = data.get("docs_url", DEFAULT_DOCS_URL).strip()

        if not title or not body:
            return {
                "output": "Both title and body are required."
            }

        if not docs_url.startswith(("http://", "https://")):
            return {
                "output": "Please provide a valid documentation URL."
            }

        llm = get_bug_triage_llm()

        # ----------------------------------------------------
        # CREW 1: BUG CREW
        # ----------------------------------------------------

        bug_agent = Agent(
            role="Bug Analyst",
            goal=(
                "Judge the severity of a bug report and write "
                "clear steps to reproduce it."
            ),
            backstory=(
                "You are a senior QA engineer. You read bug reports, "
                "decide how serious they are, and write short "
                "reproduction steps using only the given details."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        bug_task = Task(
            description=(
                "Analyse this bug report.\n\n"
                "TITLE: {title}\n"
                "DETAILS: {body}\n\n"
                "Reply in exactly this format:\n"
                "Severity: <critical, high, medium or low>\n"
                "Steps to reproduce:\n"
                "1. ...\n2. ...\n3. ...\n"
                "Do not invent details."
            ),
            expected_output=(
                "Severity followed by numbered reproduction steps."
            ),
            agent=bug_agent,
        )

        bug_crew = Crew(
            agents=[bug_agent],
            tasks=[bug_task],
            process=Process.sequential,
            verbose=False,
        )

        # ----------------------------------------------------
        # CREW 2: FEATURE CREW
        # ----------------------------------------------------

        feature_agent = Agent(
            role="Product Analyst",
            goal="Turn feature requests into clear user stories.",
            backstory=(
                "You are a product analyst who writes user stories "
                "with clear acceptance criteria."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        feature_task = Task(
            description=(
                "Write a user story for this feature request.\n\n"
                "TITLE: {title}\n"
                "DETAILS: {body}\n\n"
                "Use this format:\n"
                "User story: As a <user>, I want <goal>, "
                "so that <benefit>.\n"
                "Acceptance criteria:\n"
                "- ...\n- ...\n- ..."
            ),
            expected_output=(
                "A user story and three acceptance criteria."
            ),
            agent=feature_agent,
        )

        feature_crew = Crew(
            agents=[feature_agent],
            tasks=[feature_task],
            process=Process.sequential,
            verbose=False,
        )

        # ----------------------------------------------------
        # CREW 3: ANSWER CREW
        # ----------------------------------------------------

        docs_tool = ScrapeWebsiteTool(
            website_url=docs_url
        )

        answer_agent = Agent(
            role="Support Engineer",
            goal=(
                "Answer user questions using only official documentation."
            ),
            backstory=(
                "You are a friendly support engineer. You read "
                "documentation and answer questions accurately. "
                "If the documentation does not contain the answer, "
                "you say so honestly."
            ),
            llm=llm,
            tools=[docs_tool],
            verbose=False,
            allow_delegation=False,
            max_iter=4,
            memory=False,
        )

        answer_task = Task(
            description=(
                "Answer this user question using the documentation.\n\n"
                "TITLE: {title}\n"
                "DETAILS: {body}\n\n"
                "Use the website scraping tool to read the docs. "
                "Write a short, helpful reply in 3 to 5 sentences. "
                "If the docs do not contain the answer, say so."
            ),
            expected_output=(
                "A short and accurate reply based on documentation."
            ),
            agent=answer_agent,
        )

        answer_crew = Crew(
            agents=[answer_agent],
            tasks=[answer_task],
            process=Process.sequential,
            verbose=False,
        )

        # ----------------------------------------------------
        # BUG TRIAGE FLOW
        # ----------------------------------------------------

        class BugTriageFlow(Flow[IssueState]):

            @start()
            def read_issue(self):

                self.state.issue_id = (
                    f"ISSUE-{uuid.uuid4().hex[:5].upper()}"
                )

                print(
                    f"[read_issue] {self.state.issue_id}: "
                    f"{self.state.title}"
                )

            @listen(read_issue)
            def classify_issue(self):

                prompt = (
                    "Classify this GitHub issue into exactly ONE of: "
                    "bug, feature, question.\n"
                    "- bug: something is broken or behaves wrongly\n"
                    "- feature: a request for new functionality\n"
                    "- question: the user is asking how to do something\n"
                    "Reply with only one word.\n\n"
                    f"Title: {self.state.title}\n"
                    f"Details: {self.state.body}"
                )

                answer = str(llm.call(prompt)).strip().lower()

                self.state.issue_type = next(
                    (
                        t for t in ISSUE_TYPES
                        if re.search(rf"\b{t}\b", answer)
                    ),
                    "question"
                )

                print(
                    f"[classify_issue] type = "
                    f"{self.state.issue_type}"
                )

            @router(classify_issue)
            def route_type(self):

                return self.state.issue_type

            # Bug branch
            @listen("bug")
            async def run_bug_crew(self):

                result = await bug_crew.kickoff_async(
                    inputs={
                        "title": self.state.title,
                        "body": self.state.body,
                    }
                )

                self.state.reply = result.raw.strip()

                severity = re.search(
                    r"severity:\s*(\w+)",
                    self.state.reply,
                    re.I
                )

                level = (
                    severity.group(1).lower()
                    if severity else "unknown"
                )

                self.state.labels = [
                    "bug",
                    f"severity:{level}"
                ]

            # Feature branch
            @listen("feature")
            async def run_feature_crew(self):

                result = await feature_crew.kickoff_async(
                    inputs={
                        "title": self.state.title,
                        "body": self.state.body,
                    }
                )

                self.state.reply = result.raw.strip()

                self.state.labels = ["enhancement"]

            # Question branch
            @listen("question")
            async def run_answer_crew(self):

                result = await answer_crew.kickoff_async(
                    inputs={
                        "title": self.state.title,
                        "body": self.state.body,
                    }
                )

                self.state.reply = result.raw.strip()

                self.state.labels = ["question"]

            # Runs after any one branch finishes
            @listen(
                or_(
                    run_bug_crew,
                    run_feature_crew,
                    run_answer_crew
                )
            )
            def post_reply(self):

                print(
                    f"\n{self.state.issue_id} | "
                    f"{self.state.title}"
                )

                print(f"Labels: {self.state.labels}")
                print(f"Comment: {self.state.reply}")

                return self.state.reply

        # ----------------------------------------------------
        # RUN FLOW
        # ----------------------------------------------------

        flow = BugTriageFlow()

        await flow.kickoff_async(
            inputs={
                "title": title,
                "body": body,
            }
        )

        return {
            "output": {
                "issue_id": flow.state.issue_id,
                "title": flow.state.title,
                "issue_type": flow.state.issue_type,
                "labels": flow.state.labels,
                "reply": flow.state.reply,
            }
        }

    except Exception as e:

        return {
            "output": f"Bug Triage Flow failed: {str(e)}"
        }
# ============================================================
# PROJECT 8 - CONTENT REPURPOSING FLOW
# FLOW + CREWS + and_
# ============================================================


# ------------------------------------------------------------
# LLM
# ------------------------------------------------------------

@lru_cache(maxsize=1)
def get_content_llm():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    return LLM(
        model="gemini/gemini-3.1-flash-lite-preview",
        api_key=api_key,
        temperature=0.5,
        max_tokens=1500,
    )


# ------------------------------------------------------------
# FLOW STATE
# ------------------------------------------------------------

class ContentState(BaseModel):

    source: str = ""
    article: str = ""
    key_points: str = ""
    linkedin_post: str = ""
    twitter_thread: str = ""
    newsletter: str = ""


# ------------------------------------------------------------
# API ENDPOINT
# ------------------------------------------------------------

@app.post("/agent8", summary="Content Repurposing Flow")
async def agent8(q: Query):

    try:

        # Parse input JSON
        try:
            data = json.loads(q.input)
        except json.JSONDecodeError:
            return {
                "output": "Invalid input. Provide article or source as JSON."
            }

        source = data.get("source", "").strip()
        article = data.get("article", "").strip()

        if not source and not article:
            return {
                "output": "Please provide article text or an article URL."
            }

        # Load article from URL or supplied text
        if source:

            if not source.startswith(("http://", "https://")):
                return {
                    "output": "Please provide a valid article URL."
                }

            docs_tool = ScrapeWebsiteTool(
                website_url=source
            )

            article_content = str(docs_tool.run())

        else:
            article_content = article

        if not article_content.strip():
            return {
                "output": "No article content could be retrieved."
            }

        article_content = article_content[:8000]

        llm = get_content_llm()

        file_writer = FileWriterTool()

        # ----------------------------------------------------
        # CREW 1: LINKEDIN CREW
        # ----------------------------------------------------

        linkedin_agent = Agent(
            role="LinkedIn Writer",
            goal="Write an engaging LinkedIn post from key points.",
            backstory=(
                "You are a LinkedIn content writer. You open with "
                "a strong hook and write in a friendly, professional "
                "voice, using only the facts you are given."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        linkedin_task = Task(
            description=(
                "Write a LinkedIn post of about 150 words based "
                "on these key points:\n\n"
                "{key_points}\n\n"
                "Start with a strong one-line hook. End with a "
                "question that invites comments. Add 3 relevant "
                "hashtags at the end. Do not add facts that are "
                "not in the key points."
            ),
            expected_output=(
                "A LinkedIn post of about 150 words with a hook."
            ),
            agent=linkedin_agent,
        )

        linkedin_crew = Crew(
            agents=[linkedin_agent],
            tasks=[linkedin_task],
            process=Process.sequential,
            verbose=False,
        )

        # ----------------------------------------------------
        # CREW 2: TWITTER / X CREW
        # ----------------------------------------------------

        twitter_agent = Agent(
            role="Twitter Thread Writer",
            goal="Write a clear 6-tweet thread from key points.",
            backstory=(
                "You write punchy Twitter/X threads. Each tweet "
                "stands on its own, stays under 280 characters, "
                "and uses only the facts you are given."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        twitter_task = Task(
            description=(
                "Write a thread of exactly 6 tweets based on "
                "these key points:\n\n"
                "{key_points}\n\n"
                "Number them 1/6 to 6/6. Each tweet must be "
                "under 280 characters. Tweet 1 must be a strong "
                "hook. Do not add facts that are not in the "
                "key points."
            ),
            expected_output=(
                "A numbered 6-tweet thread, each under 280 characters."
            ),
            agent=twitter_agent,
        )

        twitter_crew = Crew(
            agents=[twitter_agent],
            tasks=[twitter_task],
            process=Process.sequential,
            verbose=False,
        )

        # ----------------------------------------------------
        # CREW 3: NEWSLETTER CREW
        # ----------------------------------------------------

        newsletter_agent = Agent(
            role="Newsletter Writer",
            goal="Write a short newsletter section from key points.",
            backstory=(
                "You write warm, concise email newsletters that "
                "busy readers enjoy, using only the facts you "
                "are given."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        newsletter_task = Task(
            description=(
                "Write a newsletter section based on these "
                "key points:\n\n"
                "{key_points}\n\n"
                "Include: a catchy subject line, a short 2 to 3 "
                "sentence intro, and exactly 3 bullet points "
                "of takeaways. Do not add facts that are not "
                "in the key points."
            ),
            expected_output=(
                "A subject line, a short intro, and 3 bullet points."
            ),
            agent=newsletter_agent,
        )

        newsletter_crew = Crew(
            agents=[newsletter_agent],
            tasks=[newsletter_task],
            process=Process.sequential,
            verbose=False,
        )

        # ----------------------------------------------------
        # CONTENT REPURPOSING FLOW
        # ----------------------------------------------------

        class RepurposeFlow(Flow[ContentState]):

            # Step 1: Load article
            @start()
            def load_article(self):

                self.state.article = article_content

                print(
                    "[load_article] Loaded "
                    f"{len(self.state.article)} characters"
                )

            # Step 2: Extract key points
            @listen(load_article)
            def extract_points(self):

                prompt = (
                    "Read this article and extract its 5 most "
                    "important key points as a short numbered list. "
                    "Use only information from the article.\n\n"
                    f"ARTICLE:\n{self.state.article}"
                )

                self.state.key_points = str(
                    llm.call(prompt)
                ).strip()

                print("[extract_points] Key points extracted")

            # Step 3: LinkedIn Crew
            @listen(extract_points)
            async def run_linkedin_crew(self):

                result = await linkedin_crew.kickoff_async(
                    inputs={
                        "key_points": self.state.key_points
                    }
                )

                self.state.linkedin_post = result.raw.strip()

                print("[run_linkedin_crew] Done")

            # Step 4: Twitter Crew
            @listen(extract_points)
            async def run_twitter_crew(self):

                result = await twitter_crew.kickoff_async(
                    inputs={
                        "key_points": self.state.key_points
                    }
                )

                self.state.twitter_thread = result.raw.strip()

                print("[run_twitter_crew] Done")

            # Step 5: Newsletter Crew
            @listen(extract_points)
            async def run_newsletter_crew(self):

                result = await newsletter_crew.kickoff_async(
                    inputs={
                        "key_points": self.state.key_points
                    }
                )

                self.state.newsletter = result.raw.strip()

                print("[run_newsletter_crew] Done")

            # Step 6: Wait for ALL three Crews using and_
            @listen(
                and_(
                    run_linkedin_crew,
                    run_twitter_crew,
                    run_newsletter_crew
                )
            )
            def publish_pack(self):

                files = {
                    "linkedin_post.md": self.state.linkedin_post,
                    "twitter_thread.md": self.state.twitter_thread,
                    "newsletter.md": self.state.newsletter,
                }

                for filename, content in files.items():

                    file_writer.run(
                        filename=filename,
                        content=content,
                        directory="content_pack",
                        overwrite=True,
                    )

                print(
                    "[publish_pack] Three files saved "
                    "in content_pack folder."
                )

        # ----------------------------------------------------
        # RUN FLOW
        # ----------------------------------------------------

        flow = RepurposeFlow()

        await flow.kickoff_async(
            inputs={
                "source": source or "provided article"
            }
        )

        return {
            "output": {
                "key_points": flow.state.key_points,
                "linkedin_post": flow.state.linkedin_post,
                "twitter_thread": flow.state.twitter_thread,
                "newsletter": flow.state.newsletter,
                "saved_files": [
                    "content_pack/linkedin_post.md",
                    "content_pack/twitter_thread.md",
                    "content_pack/newsletter.md",
                ],
            }
        }

    except Exception as e:

        return {
            "output": f"Content Repurposing Flow failed: {str(e)}"
        }
  # ============================================================
# PROJECT 9 - LEAD QUALIFICATION FLOW
# FLOW + CREWS + ROUTER + or_
# ============================================================

DEFAULT_PRODUCT = (
    "an AI chatbot that answers customer support questions "
    "for online stores"
)

DEFAULT_IDEAL_CUSTOMER = (
    "an e-commerce business that sells products online to many "
    "customers and therefore receives lots of support questions"
)


# ------------------------------------------------------------
# LLM
# ------------------------------------------------------------

@lru_cache(maxsize=1)
def get_lead_llm():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    return LLM(
        model="gemini/gemini-3.1-flash-lite-preview",
        api_key=api_key,
        temperature=0.3,
        max_tokens=1500,
    )


# ------------------------------------------------------------
# FLOW STATE
# ------------------------------------------------------------

class LeadState(BaseModel):

    lead_name: str = ""
    company: str = ""
    website: str = ""

    our_product: str = ""
    ideal_customer: str = ""

    profile: str = ""
    label: str = ""
    reason: str = ""
    action: str = ""
    email_draft: str = ""


# ------------------------------------------------------------
# API ENDPOINT
# ------------------------------------------------------------

@app.post("/agent9", summary="Lead Qualification Flow")
async def agent9(q: Query):

    try:

        # Parse JSON input
        try:
            data = json.loads(q.input)
        except json.JSONDecodeError:
            return {
                "output": "Invalid input. Provide lead details as JSON."
            }

        lead_name = data.get("lead_name", "").strip()
        company = data.get("company", "").strip()
        website = data.get("website", "").strip()

        our_product = data.get(
            "our_product", DEFAULT_PRODUCT
        ).strip()

        ideal_customer = data.get(
            "ideal_customer", DEFAULT_IDEAL_CUSTOMER
        ).strip()

        # Validate input
        if not lead_name or not company or not website:
            return {
                "output": (
                    "lead_name, company and website are required."
                )
            }

        if not website.startswith(("http://", "https://")):
            return {
                "output": "Please provide a valid website URL."
            }

        if not our_product or not ideal_customer:
            return {
                "output": "Product and ideal customer details are required."
            }

        llm = get_lead_llm()

        file_writer = FileWriterTool()

        # ----------------------------------------------------
        # CREW 1: ENRICH CREW
        # ----------------------------------------------------

        scrape_tool = ScrapeWebsiteTool()

        enrich_agent = Agent(
            role="Lead Researcher",
            goal="Find out what a company does by reading its website.",
            backstory=(
                "You are a sales researcher. You read a company's "
                "website and report only what is really written there. "
                "If the website cannot be read, you say so instead "
                "of guessing."
            ),
            llm=llm,
            tools=[scrape_tool],
            verbose=False,
            allow_delegation=False,
            max_iter=4,
            memory=False,
        )

        enrich_task = Task(
            description=(
                "Use the website scraping tool to read this website: "
                "{website}\n\n"
                "Write a short company profile of 4 to 5 lines covering:\n"
                "1. What the company does.\n"
                "2. What it sells.\n"
                "3. Who its customers are.\n"
                "4. Its approximate size if mentioned.\n\n"
                "If the website cannot be read, reply exactly: "
                "'No information available.' "
                "Do not invent details."
            ),
            expected_output=(
                "A 4 to 5 line company profile based on the website."
            ),
            agent=enrich_agent,
        )

        enrich_crew = Crew(
            agents=[enrich_agent],
            tasks=[enrich_task],
            process=Process.sequential,
            verbose=False,
        )

        # ----------------------------------------------------
        # CREW 2: OUTREACH CREW
        # ----------------------------------------------------

        outreach_agent = Agent(
            role="Sales Outreach Writer",
            goal="Write a short, personal sales email to a promising lead.",
            backstory=(
                "You write warm, specific outreach emails that mention "
                "real details about the prospect's business. You never "
                "use unsupported claims or fake statistics."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        outreach_task = Task(
            description=(
                "Write a personal outreach email under 120 words "
                "to {lead_name} at {company}.\n\n"
                "We sell: {our_product}\n\n"
                "What we know about their company:\n{profile}\n\n"
                "Include:\n"
                "- A subject line.\n"
                "- One specific detail about their business.\n"
                "- How our product may help.\n"
                "- A simple call to action for a 15-minute call.\n\n"
                "Do not invent facts about them or our results."
            ),
            expected_output=(
                "A personal email with a subject line, under 120 words."
            ),
            agent=outreach_agent,
        )

        outreach_crew = Crew(
            agents=[outreach_agent],
            tasks=[outreach_task],
            process=Process.sequential,
            verbose=False,
        )

        # ----------------------------------------------------
        # LEAD QUALIFICATION FLOW
        # ----------------------------------------------------

        class LeadFlow(Flow[LeadState]):

            # Step 1: Capture lead
            @start()
            def capture_lead(self):

                print(
                    f"[capture_lead] {self.state.lead_name} - "
                    f"{self.state.company} ({self.state.website})"
                )

            # Step 2: Enrich lead using Enrich Crew
            @listen(capture_lead)
            async def enrich_lead(self):

                result = await enrich_crew.kickoff_async(
                    inputs={
                        "website": self.state.website
                    }
                )

                self.state.profile = result.raw.strip()

                print("[enrich_lead] Company profile ready")

            # Step 3: Router - classify hot, warm or cold
            @router(enrich_lead)
            def score_lead(self):

                prompt = (
                    f"We sell {self.state.our_product}.\n"
                    f"Our ideal customer is "
                    f"{self.state.ideal_customer}.\n\n"
                    "Based on this company profile, label the lead:\n"
                    "- hot: clearly matches our ideal customer\n"
                    "- warm: partly matches or could be a fit later\n"
                    "- cold: not a fit, or not enough information\n\n"
                    f"PROFILE:\n{self.state.profile}\n\n"
                    "Reply in exactly this format:\n"
                    "label | short reason"
                )

                answer = str(llm.call(prompt)).strip()

                match = re.search(
                    r"\b(hot|warm|cold)\b",
                    answer.lower()
                )

                self.state.label = (
                    match.group(1) if match else "cold"
                )

                self.state.reason = (
                    answer.split("|", 1)[-1].strip()
                )

                print(
                    f"[score_lead] {self.state.label}"
                )

                return self.state.label

            # Step 4A: HOT lead - Outreach Crew
            @listen("hot")
            async def run_outreach_crew(self):

                result = await outreach_crew.kickoff_async(
                    inputs={
                        "lead_name": self.state.lead_name,
                        "company": self.state.company,
                        "our_product": self.state.our_product,
                        "profile": self.state.profile,
                    }
                )

                self.state.email_draft = result.raw.strip()

                safe_name = re.sub(
                    r"\W+",
                    "_",
                    self.state.company
                ).strip("_")

                file_writer.run(
                    filename=f"{safe_name}_email.md",
                    content=self.state.email_draft,
                    directory="outreach_drafts",
                    overwrite=True,
                )

                self.state.action = (
                    "Email drafted (outreach_drafts folder)"
                )

                print("[run_outreach_crew] Email draft saved")

            # Step 4B: WARM lead - Nurture list
            @listen("warm")
            def add_to_nurture(self):

                file_exists = os.path.exists(
                    "nurture_list.csv"
                )

                with open(
                    "nurture_list.csv",
                    "a",
                    newline="",
                    encoding="utf-8"
                ) as f:

                    writer = csv.writer(f)

                    if not file_exists:
                        writer.writerow([
                            "lead_name",
                            "company",
                            "website"
                        ])

                    writer.writerow([
                        self.state.lead_name,
                        self.state.company,
                        self.state.website,
                    ])

                self.state.action = (
                    "Added to weekly tips list"
                )

                print("[add_to_nurture] Lead added")

            # Step 4C: COLD lead - Archive
            @listen("cold")
            def archive_lead(self):

                file_exists = os.path.exists(
                    "archived_leads.csv"
                )

                with open(
                    "archived_leads.csv",
                    "a",
                    newline="",
                    encoding="utf-8"
                ) as f:

                    writer = csv.writer(f)

                    if not file_exists:
                        writer.writerow([
                            "lead_name",
                            "company",
                            "website",
                            "reason"
                        ])

                    writer.writerow([
                        self.state.lead_name,
                        self.state.company,
                        self.state.website,
                        self.state.reason,
                    ])

                self.state.action = "Archived, no action"

                print("[archive_lead] Lead archived")

            # Step 5: or_ - Log after selected branch finishes
            @listen(
                or_(
                    run_outreach_crew,
                    add_to_nurture,
                    archive_lead
                )
            )
            def log_lead(self):

                file_exists = os.path.exists("leads.csv")

                with open(
                    "leads.csv",
                    "a",
                    newline="",
                    encoding="utf-8"
                ) as f:

                    writer = csv.writer(f)

                    if not file_exists:
                        writer.writerow([
                            "lead_name",
                            "company",
                            "website",
                            "label",
                            "reason",
                            "action",
                        ])

                    writer.writerow([
                        self.state.lead_name,
                        self.state.company,
                        self.state.website,
                        self.state.label,
                        self.state.reason,
                        self.state.action,
                    ])

                print("[log_lead] Lead logged")

        # ----------------------------------------------------
        # RUN FLOW
        # ----------------------------------------------------

        flow = LeadFlow()

        await flow.kickoff_async(
            inputs={
                "lead_name": lead_name,
                "company": company,
                "website": website,
                "our_product": our_product,
                "ideal_customer": ideal_customer,
            }
        )

        return {
            "output": {
                "lead_name": flow.state.lead_name,
                "company": flow.state.company,
                "website": flow.state.website,
                "company_profile": flow.state.profile,
                "label": flow.state.label,
                "reason": flow.state.reason,
                "action": flow.state.action,
                "email_draft": flow.state.email_draft,
                "saved_files": (
                    [
                        f"outreach_drafts/"
                        f"{re.sub(r'\\W+', '_', company).strip('_')}_email.md"
                    ]
                    if flow.state.label == "hot"
                    else []
                ),
            }
        }

    except Exception as e:

        return {
            "output": f"Lead Qualification Flow failed: {str(e)}"
        }
  # ============================================================
# PROJECT 10 - APPROVAL REPORT FLOW
# FLOW + CREWS + HUMAN FEEDBACK
# ============================================================


# ------------------------------------------------------------
# LLM
# ------------------------------------------------------------

@lru_cache(maxsize=1)
def get_approval_llm():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    return LLM(
        model="gemini/gemini-3.1-flash-lite-preview",
        api_key=api_key,
        temperature=0.3,
        max_tokens=2000,
    )


# ------------------------------------------------------------
# DUCKDUCKGO SEARCH TOOL
# ------------------------------------------------------------

@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo and return titles, links and summaries."""

    try:

        results = DDGS().text(
            query,
            max_results=5
        )

        output = []

        for r in results:

            output.append(
                f"Title: {r['title']}\n"
                f"Link: {r['href']}\n"
                f"Summary: {r['body']}"
            )

        return (
            "\n\n".join(output)
            if output
            else "No results found."
        )

    except Exception as e:

        return f"Search failed: {str(e)}"


# ------------------------------------------------------------
# FILE WRITER
# ------------------------------------------------------------

approval_file_writer = FileWriterTool()


# ------------------------------------------------------------
# STORE REPORTS WAITING FOR HUMAN APPROVAL
# ------------------------------------------------------------

pending_reports = {}


# ------------------------------------------------------------
# FLOW STATE
# ------------------------------------------------------------

class ReportState(BaseModel):

    topic: str = ""
    audience: str = ""
    research: str = ""
    draft: str = ""
    feedback: str = ""
    revision_count: int = 0


# ------------------------------------------------------------
# APPROVAL REPORT FLOW
# ------------------------------------------------------------

class ApprovalReportFlow(Flow[ReportState]):

    @start()
    def collect_topic(self):

        print(
            f"[collect_topic] Topic: {self.state.topic} | "
            f"Audience: {self.state.audience}"
        )

    @listen(collect_topic)
    async def run_research_crew(self):

        llm = get_approval_llm()

        # ----------------------------------------------------
        # RESEARCH AGENT
        # ----------------------------------------------------

        web_researcher = Agent(
            role="Web Researcher",
            goal=(
                "Search the web about {topic} for {audience} "
                "and collect notes with source links."
            ),
            backstory=(
                "You are a careful web researcher. You search "
                "for relevant information and note the source "
                "URL of every fact. You never invent facts or sources."
            ),
            llm=llm,
            tools=[duckduckgo_search],
            verbose=False,
            allow_delegation=False,
            max_iter=5,
            memory=False,
        )

        # ----------------------------------------------------
        # FACT ANALYST
        # ----------------------------------------------------

        fact_analyst = Agent(
            role="Fact Analyst",
            goal=(
                "Pick the most useful facts about {topic} "
                "for {audience}."
            ),
            backstory=(
                "You are an analyst who reads research notes "
                "and selects the facts that matter most "
                "to a specific audience."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        # ----------------------------------------------------
        # SOURCE CHECKER
        # ----------------------------------------------------

        source_checker = Agent(
            role="Source Checker",
            goal=(
                "Make sure every fact has a source link "
                "and remove unsupported facts."
            ),
            backstory=(
                "You are a strict fact checker. A fact without "
                "a source link from the research notes is removed, "
                "never guessed."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        # ----------------------------------------------------
        # RESEARCH TASKS
        # ----------------------------------------------------

        research_task1 = Task(
            description=(
                "Research '{topic}' for this audience: {audience}. "
                "Use the DuckDuckGo Search tool. You may search "
                "2 or 3 times. Write research notes with a source "
                "URL after every fact. Do not invent information."
            ),
            expected_output=(
                "Research notes where every fact has a source URL."
            ),
            agent=web_researcher,
        )

        research_task2 = Task(
            description=(
                "From the research notes, select the 5 most "
                "useful facts for this audience: {audience}. "
                "Keep the source URL with each fact."
            ),
            expected_output=(
                "5 key facts, each with its source URL."
            ),
            agent=fact_analyst,
            context=[research_task1],
        )

        research_task3 = Task(
            description=(
                "Check the 5 facts against the original research "
                "notes. Remove any fact whose source URL does "
                "not appear in the notes. Return the verified "
                "facts followed by a Sources list of URLs."
            ),
            expected_output=(
                "Verified facts with a final list of source URLs."
            ),
            agent=source_checker,
            context=[research_task1, research_task2],
        )

        research_crew = Crew(
            agents=[
                web_researcher,
                fact_analyst,
                source_checker,
            ],
            tasks=[
                research_task1,
                research_task2,
                research_task3,
            ],
            process=Process.sequential,
            verbose=False,
        )

        result = await research_crew.kickoff_async(
            inputs={
                "topic": self.state.topic,
                "audience": self.state.audience,
            }
        )

        self.state.research = result.raw.strip()

        print("[run_research_crew] Verified research ready")

    # --------------------------------------------------------
    # WRITING CREW
    # --------------------------------------------------------

    @listen(run_research_crew)
    async def run_writing_crew(self):

        llm = get_approval_llm()

        report_writer = Agent(
            role="Report Writer",
            goal=(
                "Write a clear report about {topic} "
                "for {audience} from verified research."
            ),
            backstory=(
                "You are a professional report writer. You turn "
                "verified research into clear, well-organized "
                "reports and never add unsupported claims."
            ),
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=3,
            memory=False,
        )

        writing_task = Task(
            description=(
                "Write a report of about 500 words on '{topic}' "
                "for this audience: {audience}.\n\n"
                "VERIFIED RESEARCH:\n{research}\n\n"
                "Use Markdown with a title, introduction, "
                "3 sections, a conclusion and a Sources list "
                "at the end. Use only facts from verified research."
            ),
            expected_output=(
                "A report of about 500 words in Markdown with sources."
            ),
            agent=report_writer,
        )

        writing_crew = Crew(
            agents=[report_writer],
            tasks=[writing_task],
            process=Process.sequential,
            verbose=False,
        )

        result = await writing_crew.kickoff_async(
            inputs={
                "topic": self.state.topic,
                "audience": self.state.audience,
                "research": self.state.research,
            }
        )

        self.state.draft = result.raw.strip()

        print("[run_writing_crew] First draft written")


# ------------------------------------------------------------
# REVISION CREW
# ------------------------------------------------------------

async def revise_report(report_data):

    llm = get_approval_llm()

    report_editor = Agent(
        role="Report Editor",
        goal="Revise a report according to reviewer feedback.",
        backstory=(
            "You are an editor who carefully applies a "
            "reviewer's feedback while keeping every fact "
            "accurate and every source intact."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=3,
        memory=False,
    )

    revision_task = Task(
        description=(
            "Revise this report according to the reviewer's feedback.\n\n"
            "CURRENT REPORT:\n{draft}\n\n"
            "REVIEWER FEEDBACK:\n{feedback}\n\n"
            "VERIFIED RESEARCH (the only allowed source of facts):\n"
            "{research}\n\n"
            "Return the complete revised report in Markdown, "
            "keeping the Sources list. Do not add facts that "
            "are not in the research."
        ),
        expected_output=(
            "The complete revised report in Markdown."
        ),
        agent=report_editor,
    )

    revision_crew = Crew(
        agents=[report_editor],
        tasks=[revision_task],
        process=Process.sequential,
        verbose=False,
    )

    result = await revision_crew.kickoff_async(
        inputs={
            "draft": report_data["draft"],
            "feedback": report_data["feedback"],
            "research": report_data["research"],
        }
    )

    return result.raw.strip()


# ------------------------------------------------------------
# API 1: GENERATE REPORT
# ------------------------------------------------------------

@app.post("/agent10", summary="Approval Report Flow - Generate")
async def agent10(q: Query):

    try:

        try:
            data = json.loads(q.input)
        except json.JSONDecodeError:

            return {
                "output": "Invalid JSON input."
            }

        topic = data.get("topic", "").strip()
        audience = data.get("audience", "").strip()

        if not topic or not audience:

            return {
                "output": "Both topic and audience are required."
            }

        # Run research and writing flow
        flow = ApprovalReportFlow()

        await flow.kickoff_async(
            inputs={
                "topic": topic,
                "audience": audience,
            }
        )

        report_id = str(uuid.uuid4())

        # Store report until human review
        pending_reports[report_id] = {
            "topic": topic,
            "audience": audience,
            "research": flow.state.research,
            "draft": flow.state.draft,
            "feedback": "",
            "revision_count": 0,
        }

        return {
            "output": {
                "report_id": report_id,
                "topic": topic,
                "audience": audience,
                "status": "Awaiting human approval",
                "draft": flow.state.draft,
                "message": (
                    "Review the report and submit feedback "
                    "using POST /agent10/review."
                ),
            }
        }

    except Exception as e:

        return {
            "output": f"Approval Report Flow failed: {str(e)}"
        }


# ------------------------------------------------------------
# API 2: HUMAN REVIEW / APPROVAL
# ------------------------------------------------------------

@app.post("/agent10/review", summary="Approval Report Flow - Human Review")
async def agent10_review(q: Query):

    try:

        try:
            data = json.loads(q.input)
        except json.JSONDecodeError:

            return {
                "output": "Invalid JSON input."
            }

        report_id = data.get("report_id", "").strip()
        feedback = data.get("feedback", "").strip()

        if not report_id:

            return {
                "output": "report_id is required."
            }

        if report_id not in pending_reports:

            return {
                "output": "Report not found or review session expired."
            }

        report_data = pending_reports[report_id]

        # Empty feedback means approved
        if not feedback:

            approval_file_writer.run(
                filename="final.md",
                content=report_data["draft"],
                directory=".",
                overwrite=True,
            )

            final_report = report_data["draft"]

            del pending_reports[report_id]

            return {
                "output": {
                    "report_id": report_id,
                    "status": "Approved",
                    "revision_count": report_data["revision_count"],
                    "final_report": final_report,
                    "saved_file": "final.md",
                }
            }

        # Determine whether feedback requests changes
        llm = get_approval_llm()

        prompt = (
            "A reviewer read a report and gave this feedback:\n"
            f"\"{feedback}\"\n\n"
            "Does the feedback approve the report as it is, "
            "or ask for changes?\n"
            "Reply with exactly one word: approved or revise."
        )

        answer = str(llm.call(prompt)).strip().lower()

        decision = (
            "approved"
            if "approved" in answer and "revise" not in answer
            else "revise"
        )

        # If feedback indicates approval
        if decision == "approved":

            approval_file_writer.run(
                filename="final.md",
                content=report_data["draft"],
                directory=".",
                overwrite=True,
            )

            final_report = report_data["draft"]

            del pending_reports[report_id]

            return {
                "output": {
                    "report_id": report_id,
                    "status": "Approved",
                    "revision_count": report_data["revision_count"],
                    "final_report": final_report,
                    "saved_file": "final.md",
                }
            }

        # Feedback requests revision
        report_data["feedback"] = feedback

        revised_draft = await revise_report(report_data)

        report_data["draft"] = revised_draft
        report_data["revision_count"] += 1

        return {
            "output": {
                "report_id": report_id,
                "status": "Revised - Awaiting human approval",
                "revision_count": report_data["revision_count"],
                "feedback_applied": feedback,
                "revised_report": revised_draft,
                "message": (
                    "Review the revised report. Submit an empty "
                    "feedback string to approve it, or provide "
                    "further changes."
                ),
            }
        }

    except Exception as e:

        return {
            "output": f"Human review failed: {str(e)}"
        }