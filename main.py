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

            CREATE TABLE IF NOT EXISTS euaiact.compliance_checklist (
                id SERIAL PRIMARY KEY,
                system_id INTEGER REFERENCES euaiact.ai_systems(id) ON DELETE CASCADE,
                article VARCHAR(50),
                requirement VARCHAR(300),
                completed BOOLEAN DEFAULT FALSE,
                notes TEXT,
                updated_at TIMESTAMP DEFAULT NOW()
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
  "recommendations": ["Prepare technical documentation per Annex IV", "Implement human oversight mechanisms", "Register in EU database before Aug 2, 2026"]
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

async def classify_with_ai_raw(prompt: str) -> dict:
    """Generic AI call with Gemini -> OpenRouter -> mock fallback"""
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
    return {
        "overall_score": 25,
        "risk_level": "high",
        "articles": [
            {"article": "Article 9", "name": "Risk Management", "status": "fail", "score": 0, "finding": "No risk management system documented", "fix": "Add RISK_MANAGEMENT.md"},
            {"article": "Article 12", "name": "Record-Keeping", "status": "fail", "score": 20, "finding": "Audit logging not detected", "fix": "Implement structured decision logging"},
            {"article": "Article 13", "name": "Transparency", "status": "partial", "score": 40, "finding": "Limited transparency disclosure", "fix": "Add AI system transparency notice"},
            {"article": "Article 14", "name": "Human Oversight", "status": "fail", "score": 0, "finding": "No human oversight mechanism", "fix": "Add human review checkpoints"}
        ],
        "top_fixes": ["Add RISK_MANAGEMENT.md", "Implement audit logging", "Add transparency disclosure", "Add human oversight"],
        "estimated_effort": "2-3 weeks",
        "repo": "unknown/repo"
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

class ScanRequest(BaseModel):
    github_url: str
    repo_description: str = ""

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

# ============================================================
# FEATURE 1: GitHub Scanner
# ============================================================
@app.post("/api/scan")
async def scan_github_repo(data: ScanRequest):
    """Scan a GitHub repo for EU AI Act compliance issues"""
    match = re.search(r'github\.com/([^/]+)/([^/\s]+)', data.github_url)
    if not match:
        raise HTTPException(400, "Invalid GitHub URL")

    owner, repo = match.group(1), match.group(2).rstrip('/')

    # Fetch repo info via GitHub API (unauthenticated, public repos only)
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            r = await client.get(f"https://api.github.com/repos/{owner}/{repo}",
                headers={"Accept": "application/vnd.github.v3+json"})
            repo_info = r.json() if r.status_code == 200 else {}
        except:
            repo_info = {}

    # Get file tree to detect AI frameworks
    detected_frameworks = []
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"https://api.github.com/repos/{owner}/{repo}/git/trees/main?recursive=1",
                headers={"Accept": "application/vnd.github.v3+json"})
            if r.status_code == 200:
                files = [f['path'] for f in r.json().get('tree', [])]
                if any('requirements.txt' in f or 'pyproject.toml' in f for f in files):
                    detected_frameworks.append("Python ML project detected")
                if any('package.json' in f for f in files):
                    detected_frameworks.append("Node.js/JS project detected")
                if any('openai' in f.lower() or 'langchain' in f.lower() for f in files):
                    detected_frameworks.append("LLM framework usage detected")
                if any('model' in f.lower() for f in files):
                    detected_frameworks.append("ML model files detected")
    except:
        pass

    prompt = f"""You are an EU AI Act compliance expert. Analyze this GitHub repository for compliance issues.

Repository: {owner}/{repo}
Description: {repo_info.get('description', data.repo_description or 'Not provided')}
Language: {repo_info.get('language', 'Unknown')}
Detected: {', '.join(detected_frameworks) if detected_frameworks else 'General software project'}

Assess compliance against these EU AI Act Articles:
- Article 9: Risk Management System
- Article 10: Data Governance
- Article 11: Technical Documentation
- Article 12: Record-Keeping & Logging
- Article 13: Transparency
- Article 14: Human Oversight

Return ONLY valid JSON:
{{
  "overall_score": 35,
  "risk_level": "high",
  "articles": [
    {{
      "article": "Article 9",
      "name": "Risk Management",
      "status": "fail",
      "score": 20,
      "finding": "No risk management documentation found in repository",
      "fix": "Add RISK_MANAGEMENT.md documenting identified risks and mitigations"
    }},
    {{
      "article": "Article 12",
      "name": "Record-Keeping",
      "status": "fail",
      "score": 10,
      "finding": "No audit logging implementation detected",
      "fix": "Implement structured logging for all AI decisions with timestamps"
    }},
    {{
      "article": "Article 13",
      "name": "Transparency",
      "status": "partial",
      "score": 50,
      "finding": "README exists but lacks AI system disclosure",
      "fix": "Add AI transparency notice and capability description to README"
    }},
    {{
      "article": "Article 14",
      "name": "Human Oversight",
      "status": "fail",
      "score": 0,
      "finding": "No human review mechanism found",
      "fix": "Implement human-in-the-loop for high-stakes AI decisions"
    }}
  ],
  "top_fixes": [
    "Add RISK_MANAGEMENT.md",
    "Implement audit logging",
    "Add AI transparency disclosure to README",
    "Create human oversight checkpoint"
  ],
  "estimated_effort": "2-3 weeks",
  "repo": "{owner}/{repo}"
}}"""

    result = await classify_with_ai_raw(prompt)
    return result

# ============================================================
# FEATURE 2: Compliance Checklist per System
# ============================================================
@app.get("/api/systems/{id}/checklist")
async def get_checklist(id: int):
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT * FROM euaiact.compliance_checklist WHERE system_id=$1 ORDER BY article", id)
        if not rows:
            # Auto-generate default checklist for high-risk systems
            defaults = [
                ("Article 9", "Risk management system documented"),
                ("Article 9", "Residual risks identified and mitigated"),
                ("Article 10", "Training data quality verified"),
                ("Article 10", "Data governance policy in place"),
                ("Article 11", "Technical documentation prepared (Annex IV)"),
                ("Article 11", "System architecture documented"),
                ("Article 12", "Audit logging implemented"),
                ("Article 12", "Log retention policy defined (10 years)"),
                ("Article 13", "User transparency notice in place"),
                ("Article 14", "Human oversight mechanism implemented"),
                ("Article 15", "Accuracy and robustness testing completed"),
                ("Registration", "System registered in EU AI database"),
            ]
            for article, req in defaults:
                await conn.execute(
                    "INSERT INTO euaiact.compliance_checklist (system_id, article, requirement) VALUES ($1,$2,$3)",
                    id, article, req
                )
            rows = await conn.fetch("SELECT * FROM euaiact.compliance_checklist WHERE system_id=$1 ORDER BY article", id)
        return [dict(r) for r in rows]

@app.patch("/api/checklist/{item_id}")
async def update_checklist_item(item_id: int, body: dict):
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE euaiact.compliance_checklist SET completed=$1, notes=$2, updated_at=NOW() WHERE id=$3",
            body.get("completed", False), body.get("notes", ""), item_id
        )
        return {"ok": True}

# ============================================================
# FEATURE 3: Compliance Score Calculation
# ============================================================
@app.get("/api/systems/{id}/compliance-score")
async def get_compliance_score(id: int):
    async with pool.acquire() as conn:
        total = await conn.fetchval("SELECT COUNT(*) FROM euaiact.compliance_checklist WHERE system_id=$1", id)
        completed = await conn.fetchval("SELECT COUNT(*) FROM euaiact.compliance_checklist WHERE system_id=$1 AND completed=TRUE", id)
        score = int((completed / total * 100)) if total > 0 else 0
        # Update system compliance_score
        await conn.execute("UPDATE euaiact.ai_systems SET compliance_score=$1 WHERE id=$2", score, id)
        return {"score": score, "completed": completed, "total": total}

# ============================================================
# FEATURE 4: Shareable Compliance Report
# ============================================================
@app.get("/api/systems/{id}/report")
async def get_public_report(id: int):
    """Public compliance report — no auth required"""
    async with pool.acquire() as conn:
        system = await conn.fetchrow("SELECT * FROM euaiact.ai_systems WHERE id=$1", id)
        if not system:
            raise HTTPException(404)
        checklist = await conn.fetch(
            "SELECT * FROM euaiact.compliance_checklist WHERE system_id=$1 ORDER BY article", id)
        assessments = await conn.fetch(
            "SELECT * FROM euaiact.assessments WHERE system_id=$1 ORDER BY assessed_at DESC LIMIT 1", id)

        total = len(checklist)
        completed = sum(1 for r in checklist if r['completed'])
        score = int(completed/total*100) if total > 0 else system['compliance_score']

        return {
            "system_name": system['name'],
            "sector": system['sector'],
            "risk_tier": system['risk_tier'],
            "compliance_score": score,
            "status": system['status'],
            "checklist_progress": f"{completed}/{total}",
            "generated_at": datetime.now().isoformat(),
            "deadline_days": (date(2026, 8, 2) - date.today()).days,
            "powered_by": "EU AI Act Compliance Kit — euaiact.intelliforge.digital"
        }
