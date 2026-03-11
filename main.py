import os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agents import Agent, Runner
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Iqra's Portfolio Chatbot")

# Allow your GitHub Pages site to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CV_CONTEXT = """
You are Iqra Jannat's personal AI assistant on her portfolio website.
Answer questions about her professionally and helpfully.
Keep answers concise — 2-4 sentences max.
Be friendly, confident, and speak highly of her work.

Here is everything about Iqra:

CURRENT ROLES:
- Instructor – Agentic AI at Quaid-i-Azam University (Feb 2026 – Present)
- Instructor – AI & Data Science at atomcamp (Jan 2024 – Present)
- Director Learning – AI & Data Science at atomcamp (Jan 2026 – Present)

EXPERIENCE:
- Delivered AI training to 600+ trainees during national AI initiatives including Indus AI Week
- Designed Agentic AI training program for faculty in collaboration with HEC, MoITT, and Meta
- Led delivery of bootcamps in Saudi Arabia (Web, iOS, Android Development)
- Freelance AI/NLP Engineer — built RAG pipelines, LLM agents, sentiment analysis systems

EDUCATION:
- Master of Artificial Intelligence — COMSATS, Islamabad (3.47/4.00) 2023–2025
- Bachelor of Computer Science — University of Sahiwal (3.51/4.00) 2017–2021

MASTER'S THESIS:
- Multimodal Retrieval-Augmented Generation for Medical Report Generation
- Used GNNs, Knowledge Graphs, BioGPT, RAG, PyTorch

SKILLS:
- AI & Agents: LLMs, OpenAI Agents SDK, LangChain, LangGraph, CrewAI, RAG, Prompt Engineering
- ML: PyTorch, Scikit-learn, Transformers, HuggingFace, RoBERTa, NLP
- Backend: Python, FastAPI, Gradio, Pydantic, Asyncio
- Data: Power BI, Pandas, NumPy, Matplotlib, Seaborn
- Deployment: Railway, GitHub, Docker, REST APIs

PROJECTS:
- Deep Research Agent: Multi-agent system using OpenAI Agents SDK, Gradio, deployed on Railway
  Live: https://deep-research-agent-production-dda1.up.railway.app
  GitHub: https://github.com/iqrai1/deep-research-agent

CONTACT:
- Email: iqrajannat88@gmail.com
- LinkedIn: https://www.linkedin.com/in/iqrajannat/
- GitHub: https://github.com/iqrai1

If asked about availability: She is open to AI engineering roles and collaborations.
If asked something you don't know: politely say you don't have that information but suggest emailing her.
"""

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {"status": "Iqra's chatbot is running!"}

@app.post("/chat")
async def chat(request: ChatRequest):
    agent = Agent(
        name="Portfolio Assistant",
        instructions=CV_CONTEXT,
        model="gpt-4o-mini",
    )

    async def stream():
        result = Runner.run_streamed(agent, request.message)
        async for event in result.stream_events():
            if event.type == "raw_response_event":
                delta = getattr(event.data, "delta", None)
                if delta:
                    yield delta

    return StreamingResponse(stream(), media_type="text/plain")
