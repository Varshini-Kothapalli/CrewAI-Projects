# CrewAI Projects

A collection of 10 Agentic AI projects developed using CrewAI and FastAPI.

## Projects

1. Blog Generation
2. Competitor Analysis
3. Meeting Notes Generator
4. Data Report Generator
5. Customer Support Flow
6. Resume Screening Flow
7. Bug Triage Flow
8. Content Repurposing Flow
9. Lead Qualification Flow
10. Approval Report Flow

## Technologies Used

- Python
- CrewAI
- CrewAI Tools
- FastAPI
- Pydantic

## API Endpoints

| Endpoint | Project |
|---|---|
| `/agent1` | Blog Generation |
| `/agent2` | Competitor Analysis |
| `/agent3` | Meeting Notes Generator |
| `/agent4` | Data Report Generator |
| `/agent5` | Customer Support Flow |
| `/agent6` | Resume Screening Flow |
| `/agent7` | Bug Triage Flow |
| `/agent8` | Content Repurposing Flow |
| `/agent9` | Lead Qualification Flow |
| `/agent10` | Approval Report Flow |
| `/agent10/review` | Review and Approval |

## Setup Instructions

1. Clone the repository.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Set the `GEMINI_API_KEY` environment variable.
4. Start the FastAPI server:

   `uvicorn app:app --host 0.0.0.0 --port 8000`

5. Open `/docs` to test the API endpoints using Swagger UI.

## Environment Variables

- `GEMINI_API_KEY` – API key required for Gemini integration.

## Author

Varshini Kothapalli
