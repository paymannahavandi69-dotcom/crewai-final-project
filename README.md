# 🤖 CrewAI Multi-Agent System

A production-ready, full-stack multi-agent AI application built with **CrewAI**, **FastAPI**, and **Streamlit**. This system simulates a team of four specialized AI agents working sequentially to generate high-quality, researched reports on any given topic.

## ✨ Features

- **4-Agent Team**: Includes a Researcher, Data Analyst, Report Writer, and Quality Reviewer.
- **FastAPI Backend**: Asynchronous REST API endpoints for triggering the agent workflow.
- **Streamlit Frontend**: A clean, interactive user interface to input topics and view generated reports.
- **Local Memory**: Utilizes Ollama and `mxbai-embed-large` for local, privacy-focused vector embeddings.
- **Groq LLM Integration**: Blazing-fast inference using Groq's `gpt-oss-20b` model.
- **Robust Logging**: Suppressed noisy framework logs for a clean production terminal output.

## 🛠️ Tech Stack

- **Backend**: Python, FastAPI, Uvicorn
- **Frontend**: Streamlit
- **AI Framework**: CrewAI, LiteLLM
- **LLM Provider**: Groq API
- **Embeddings**: Ollama (`mxbai-embed-large`)

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/crewai-final-project.git
   cd crewai-final-project
