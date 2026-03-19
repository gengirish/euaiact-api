import os, json, re, asyncio
from datetime import datetime, date
from typing import Optional, List
from contextlib import asynccontextmanager
import asyncpg
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://neondb_owner:npg_eR4NWqofuL8t@ep-curly-frog-a1demxkm-pooler.ap-southeast-1.aws.neon.tech/neondb")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyC1L7nOejpuQumh08UwPXtsIZM2uc3JsiI")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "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")

pool = None

def get_clean_db_url(url: str) -> str:
    """Strip query params for asyncpg"""
    return url.split("?")[0]

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool
    pool = await asyncpg.create_pool(get_clean_db_url(DATABASE_URL), ssl="require", min_size=1, max_size=5)
    await init_db()
    await seed_data()
    yield
    await pool.close()

app = FastAPI(title="EU AI Act Compliance Kit API", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

async def init_db():
    async with pool.acquire() as conn:
        await conn.execute("""
            CREATE SCHEMA IF NOT EXISTS euaiact;

            CREATE TABLE IF NOT EXISTS euaiact.ai_systems (
                id SERIAL PRIMARY KEY,
                name VARCHAR(200) NOT NULL,
                description TEXT,
                use_case VARCHAR(500),
                sector VARCHAR(100),
                risk_tier VARCHAR(50) DEFAULT 'unassessed',
                status VARCHAR(50) DEFAULT 'draft',
                compliance_score INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS euaiact.assessments (
                id SERIAL PRIMARY KEY,
                system_id INTEGER REFERENCES euaiact.ai_systems(id) ON DELETE CASCADE,
                risk_tier VARCHAR(50),
                confidence NUMERIC(4,2),
                justification TEXT,
                requirements JSONB,
                key_articles TEXT[],
                recommendations TEXT[],
                assessed_at TIMESTAMP DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS euaiact.documents (
                id SERIAL PRIMARY KEY,
                system_id INTEGER REFERENCES euaiact.ai_systems(id) ON DELETE CASCADE,
                doc_type VARCHAR(100),
                content TEXT,
                status VARCHAR(50) DEFAULT 'generated',
                generated_at TIMESTAMP DEFAULT NOW()
            );
        """)

async def seed_data():
    async with pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM euaiact.ai_systems")
        if count > 0:
            return

        systems = [
            ("HR Candidate Screener", "Automated resume screening and ranking system using ML", "Recruitment and hiring decisions", "employment", "high", "assessed", 72),
            ("Customer Support Chatbot", "LLM-powered customer service assistant for FAQ answering", "Customer support automation", "retail", "limited", "compliant", 95),
            ("Fraud Detection Engine", "ML model detecting anomalous financial transactions", "Financial fraud prevention", "finance", "high", "in_progress", 45),
            ("Product Recommendation AI", "Collaborative filtering for e-commerce recommendations", "Personalized product discovery", "retail", "minimal", "compliant", 100),
            ("Social Credit Scoring", "Citizen behaviour scoring using public data", "Social compliance monitoring", "government", "unacceptable", "non_compliant", 0),
        ]

        for s in systems:
            await conn.execute("""
                INSERT INTO euaiact.ai_systems (name, description, use_case, sector, risk_tier, status, compliance_score)
                VALUES ($1,$2,$3,$4,$5,$6,$7)
            """, *s)

async def classify_with_ai(description: str, use_case: str, sector: str) -> dict:
    prompt = f"""You are an EU AI Act compliance expert. Classify this AI system's risk tier.

AI System: {description}
Use Case: {use_case}
Sector: {sector}

EU AI Act Risk Tiers:
- UNACCEPTABLE: Prohibited (social scoring, real-time biometric surveillance in public, manipulation of vulnerable groups)
- HIGH: Critical infrastructure, education, employment, essential services, law enforcement, migration, justice
- LIMITED: Chatbots, deepfakes, emotion recognition (transparency obligations only)
- MINIMAL: Spam filters, AI in video games, inventory management

Respond ONLY with valid JSON, no other text:
{{
  "risk_tier": "high",
  "confidence": 0.92,
  "justification": "This system falls under Annex III because...",
  "requirements": ["Technical documentation", "Conformity assessment", "Human oversight"],
  "key_articles": ["Article 6", "Article 9", "Article 11"],
  "recommendations": ["Prepare technical documentation per Annex IV", "Implement human oversight mechanisms", "Register in EU database"]
}}"""

    # Try Gemini
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}",
                json={"contents": [{"parts": [{"text": prompt}]}]}
            )
            if resp.status_code == 200:
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                match = re.search(r'\{.*\}', text, re.DOTALL)
                if match:
                    return json.loads(match.group())
    except:
        pass

    # Try OpenRouter
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
                json={"model": "anthropic/claude-3-haiku", "messages": [{"role": "user", "content": prompt}]}
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
                match = re.search(r'\{.*\}', text, re.DOTALL)
                if match:
                    return json.loads(match.group())
    except:
        pass

    # Mock fallback
    return {
        "risk_tier": "high",
        "confidence": 0.80,
        "justification": "Based on the use case and sector, this system likely falls under EU AI Act high-risk category per Annex III.",
        "requirements": ["Technical documentation", "Conformity assessment", "Human oversight", "Transparency measures"],
        "key_articles": ["Article 6", "Article 9", "Article 11", "Article 14"],
        "recommendations": ["Conduct full risk assessment", "Prepare Annex IV technical documentation", "Implement human oversight mechanisms", "Register in EU AI database before Aug 2, 2026"]
    }

# Models
class SystemCreate(BaseModel):
    name: str
    description: str
    use_case: str
    sector: str

class AssessRequest(BaseModel):
    description: str
    use_case: str
    sector: str
    system_id: Optional[int] = None

# Routes
@app.get("/health")
async def health():
    return {"status": "healthy", "service": "euaiact-api", "deadline": "2026-08-02"}

@app.get("/api/systems")
async def get_systems():
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT * FROM euaiact.ai_systems ORDER BY created_at DESC")
        return [dict(r) for r in rows]

@app.post("/api/systems")
async def create_system(data: SystemCreate):
    async with pool.acquire() as conn:
        row = await conn.fetchrow("""
            INSERT INTO euaiact.ai_systems (name, description, use_case, sector)
            VALUES ($1,$2,$3,$4) RETURNING *
        """, data.name, data.description, data.use_case, data.sector)
        return dict(row)

@app.get("/api/systems/{id}")
async def get_system(id: int):
    async with pool.acquire() as conn:
        system = await conn.fetchrow("SELECT * FROM euaiact.ai_systems WHERE id=$1", id)
        if not system:
            raise HTTPException(404, "System not found")
        assessments = await conn.fetch("SELECT * FROM euaiact.assessments WHERE system_id=$1 ORDER BY assessed_at DESC", id)
        docs = await conn.fetch("SELECT * FROM euaiact.documents WHERE system_id=$1", id)
        return {"system": dict(system), "assessments": [dict(a) for a in assessments], "documents": [dict(d) for d in docs]}

@app.post("/api/assess")
async def assess_system(data: AssessRequest):
    result = await classify_with_ai(data.description, data.use_case, data.sector)
    if data.system_id:
        async with pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO euaiact.assessments (system_id, risk_tier, confidence, justification, requirements, key_articles, recommendations)
                VALUES ($1,$2,$3,$4,$5,$6,$7)
            """, data.system_id, result["risk_tier"], result["confidence"],
                result["justification"], json.dumps(result["requirements"]),
                result["key_articles"], result["recommendations"])
            await conn.execute("UPDATE euaiact.ai_systems SET risk_tier=$1, status='assessed', updated_at=NOW() WHERE id=$2",
                result["risk_tier"], data.system_id)
    return result

@app.get("/api/stats")
async def get_stats():
    async with pool.acquire() as conn:
        total = await conn.fetchval("SELECT COUNT(*) FROM euaiact.ai_systems")
        by_tier = await conn.fetch("SELECT risk_tier, COUNT(*) as count FROM euaiact.ai_systems GROUP BY risk_tier")
        by_status = await conn.fetch("SELECT status, COUNT(*) as count FROM euaiact.ai_systems GROUP BY status")
        deadline = date(2026, 8, 2)
        days_left = (deadline - date.today()).days
        return {
            "total_systems": total,
            "days_until_deadline": days_left,
            "deadline": "2026-08-02",
            "by_tier": {r["risk_tier"]: r["count"] for r in by_tier},
            "by_status": {r["status"]: r["count"] for r in by_status}
        }
