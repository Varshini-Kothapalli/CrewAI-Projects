# CrewAI Projects

A collection of 10 Agentic AI projects built using CrewAI and FastAPI. This repository demonstrates different agent architectures, including sequential and hierarchical crews, parallel tasks, custom tools, routing, and human-in-the-loop workflows.

## Projects

| # | Project Name | Description |
|---|---|---|
| 1 | Blog Generation | Generates structured blog posts using AI agents. |
| 2 | Competitor Analysis | Analyzes competitors and generates comparative reports. |
| 3 | Meeting Notes Generator | Summarizes meeting discussions and extracts important action items. |
| 4 | Data Report Generator | Analyzes datasets and generates structured reports. |
| 5 | Customer Support Flow | Classifies customer queries and routes them to appropriate support categories. |
| 6 | Resume Screening Flow | Evaluates resumes against job descriptions. |
| 7 | Bug Triage Flow | Classifies software issues and generates triage recommendations. |
| 8 | Content Repurposing Flow | Converts content into multiple formats for different platforms. |
| 9 | Lead Qualification Flow | Evaluates leads and generates suitable follow-up recommendations. |
| 10 | Approval Report Flow | Generates reports and supports human review, approval, and revisions. |

## Technologies Used

- Python
- CrewAI
- CrewAI Tools
- FastAPI
- Google Gemini API
- Pydantic
- Pandas

## Project Structure

```text
CrewAI-Projects/
│
├── app.py
├── requirements.txt
└── README.md
```

All 10 projects are integrated into a single FastAPI application.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Varshini-Kothapalli/CrewAI-Projects.git
cd CrewAI-Projects
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API Key

Set your Gemini API key as an environment variable.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="your-api-key"
```

### 4. Run the application

```bash
uvicorn app:app --reload
```

### 5. Open API Documentation

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

All projects are accessible through individual FastAPI endpoints.

| Method | Endpoint | Project |
|---|---|---|
| POST | `/agent1` | Blog Generation |
| POST | `/agent2` | Competitor Analysis |
| POST | `/agent3` | Meeting Notes Generator |
| POST | `/agent4` | Data Report Generator |
| POST | `/agent5` | Customer Support Flow |
| POST | `/agent6` | Resume Screening Flow |
| POST | `/agent7` | Bug Triage Flow |
| POST | `/agent8` | Content Repurposing Flow |
| POST | `/agent9` | Lead Qualification Flow |
| POST | `/agent10` | Approval Report Flow |
| POST | `/agent10/review` | Report Review and Approval |

### Example Request

```json
{
  "input": "Write a blog about Artificial Intelligence."
}
```

### Example Response

```json
{
  "output": "Generated content..."
}
```

The exact input fields depend on the project.

## Deployment

The application is deployed using Render.

**Live Backend:** https://crewai-projects-wkfy.onrender.com

**API Documentation:** https://crewai-projects-wkfy.onrender.com/docs

The application uses the following deployment configuration:

Build Command:

```bash
pip install -r requirements.txt
```

Start Command:

```bash
uvicorn app:app --host 0.0.0.0 --port $PORT
```

Environment Variable:

```text
GEMINI_API_KEY
```
