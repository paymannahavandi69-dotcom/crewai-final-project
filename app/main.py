import asyncio
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI
from pydantic import BaseModel

from app.crew_builder import build_crew
from app.config import API_TIMEOUT, GROQ_MODEL

app = FastAPI(title="CrewAI Multi-Agent API")

executor = ThreadPoolExecutor(max_workers=4)


class CrewRequest(BaseModel):
    topic: str
    model: str = GROQ_MODEL


@app.post("/run")
async def run_crew(request: CrewRequest):
    crew = build_crew(request.topic, request.model)
    loop = asyncio.get_event_loop()

    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(executor, crew.kickoff, {"topic": request.topic}),
            timeout=API_TIMEOUT,
        )
        return {
            "topic": request.topic,
            "model": request.model,
            "result": result.raw,
            "status": "success",
        }
    except asyncio.TimeoutError:
        return {
            "topic": request.topic,
            "model": request.model,
            "result": "Request timed out.",
            "status": "timeout",
        }
    except Exception as e:
        return {
            "topic": request.topic,
            "model": request.model,
            "result": str(e),
            "status": "error",
        }