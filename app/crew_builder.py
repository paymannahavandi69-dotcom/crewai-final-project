import crewai.llms.cache as _crewai_cache
_crewai_cache.mark_cache_breakpoint = lambda msg: msg

import os
import logging
import warnings
from crewai import Agent, Task, Crew, Process, LLM, Memory

from app.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
)

logging.getLogger("root").setLevel(logging.CRITICAL)
logging.getLogger("crewai").setLevel(logging.CRITICAL)
logging.getLogger("litellm").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

os.environ["OPENAI_API_KEY"] = GROQ_API_KEY
os.environ["OPENAI_API_BASE"] = "https://api.groq.com/openai/v1"


def build_memory() -> Memory:
    llm = LLM(model=f"groq/{GROQ_MODEL}", api_key=GROQ_API_KEY)
    return Memory(
        llm=llm,
        embedder={
            "provider": "ollama",
            "config": {
                "model": EMBEDDING_MODEL,
                "base_url": OLLAMA_BASE_URL,
            },
        },
    )


def build_crew(topic: str, model_name: str = GROQ_MODEL) -> Crew:
    llm = LLM(model=f"groq/{model_name}", api_key=GROQ_API_KEY)

    researcher = Agent(
        role="Senior Researcher",
        goal=f"Collect accurate information about {topic}",
        backstory="You are an experienced researcher who gathers data from reliable sources.",
        llm=llm,
        verbose=True,
    )

    analyst = Agent(
        role="Data Analyst",
        goal="Analyze collected information and extract patterns",
        backstory="You are a precise analyst who finds key insights.",
        llm=llm,
        verbose=True,
    )

    writer = Agent(
        role="Report Writer",
        goal="Write a final report based on analysis",
        backstory="You are a skilled writer who simplifies complex information.",
        llm=llm,
        verbose=True,
    )

    reviewer = Agent(
        role="Reviewer",
        goal="Review and improve the final report",
        backstory="You are a detail-oriented editor.",
        llm=llm,
        verbose=True,
    )

    research_task = Task(
        description=f"Research {topic} and collect key information.",
        expected_output=f"A list of key facts about {topic}",
        agent=researcher,
    )

    analysis_task = Task(
        description="Analyze the collected information and find main patterns.",
        expected_output="A structured analysis with key insights",
        agent=analyst,
        context=[research_task],
    )

    write_task = Task(
        description="Write a final report based on the analysis.",
        expected_output=f"A complete and readable report about {topic}",
        agent=writer,
        context=[analysis_task],
    )

    review_task = Task(
        description="Review and improve the final report.",
        expected_output="A polished, high-quality report",
        agent=reviewer,
        context=[write_task],
    )

    return Crew(
        agents=[researcher, analyst, writer, reviewer],
        tasks=[research_task, analysis_task, write_task, review_task],
        process=Process.sequential,
        memory=build_memory(),
        verbose=True,
    )