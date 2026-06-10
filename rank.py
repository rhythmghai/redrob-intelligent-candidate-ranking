#!/usr/bin/env python3
"""
Redrob Hackathon — Intelligent Candidate Ranking Pipeline v8

Two-stage pipeline:
  Stage 1: Rule-based scoring + semantic similarity → top 300
  Stage 2: Cross-encoder neural reranker → final top 100

Workflow (3 commands, run in order):

  # Step 1: Precompute bi-encoder embeddings (run once, ~10 min)
  python rank_v8.py --precompute --candidates candidates.jsonl

  # Step 2: Download and cache cross-encoder model (run once, ~2 min)
  python rank_v8.py --download-reranker

  # Step 3: Full ranking (must finish in <5 min, no network)
  python rank_v8.py --candidates candidates.jsonl --out team_hackrats_v8.csv
"""

import argparse
import csv
import gzip
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path

REFERENCE_DATE = date(2026, 6, 7)

# Paths for cached models/embeddings — created automatically
EMBEDDINGS_PATH  = "cache/embeddings.npz"
RERANKER_PATH    = "cache/cross_encoder"
STAGE1_POOL_SIZE = 500   # candidates passed to cross-encoder

# ─────────────────────────────────────────────────────────────────────────────
# JD Text — used for both bi-encoder and cross-encoder
# ─────────────────────────────────────────────────────────────────────────────

JD_TEXT = """
Senior AI Engineer — Redrob, Pune / Noida

We are building the intelligence layer of Redrob's recruiter platform.
You will own the ranking, retrieval, and matching systems that connect
candidates to jobs at scale.

Responsibilities:
- Design and ship production embeddings-based retrieval systems
- Build and maintain ranking models for candidate-JD matching
- Implement evaluation frameworks: NDCG, MRR, MAP
- Run A/B tests to measure retrieval and ranking quality online
- Migrate keyword-based search to hybrid retrieval (BM25 + dense)
- Own offline-to-online evaluation harness for ranking systems

Requirements:
- 5-9 years experience in applied ML, with 4+ in retrieval/ranking
- Production experience with embedding-based retrieval systems
- Vector databases: Pinecone, Weaviate, Qdrant, FAISS, Elasticsearch
- Evaluation frameworks: NDCG, MRR, MAP
- Hybrid search: BM25 + dense retrieval
- Python proficiency
- Learning-to-rank: LambdaMART, XGBoost-rank
- Fine-tuning: LoRA, QLoRA

Location: Pune or Noida (hybrid). Open to relocation. No visa sponsorship.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Skill Category Normalization
# ─────────────────────────────────────────────────────────────────────────────

SKILL_CATEGORIES = {
    "VECTOR_DB": {
        "pinecone", "qdrant", "weaviate", "milvus", "faiss", "opensearch",
        "elasticsearch", "chroma", "chromadb", "pgvector", "redis vector",
        "vector database", "vector db", "vector store", "vector index",
        "vector search", "ann search", "approximate nearest neighbor",
        "dense vector retrieval", "hnsw", "ivf index",
    },
    "RETRIEVAL": {
        "semantic search", "dense retrieval", "hybrid search", "hybrid retrieval",
        "bm25", "sparse retrieval", "information retrieval", "retrieval",
        "embedding-based retrieval", "embedding retrieval", "neural retrieval",
        "search relevance", "search ranking", "two-stage retrieval",
        "bi-encoder", "cross-encoder", "retrieval system",
    },
    "EMBEDDINGS": {
        "embeddings", "embedding", "sentence-transformers", "sentence transformers",
        "sentence bert", "sbert", "openai embedding", "text embedding",
        "bge", "e5", "instructor embedding", "embedding model",
        "embedding drift", "embedding pipeline", "semantic embedding",
        "dense embedding", "sparse embedding",
    },
    "RANKING": {
        "ranking", "ranking model", "ranking system", "learning to rank",
        "learn to rank", "ltr", "lambdamart", "xgboost rank",
        "pointwise ranking", "pairwise ranking", "listwise ranking",
        "relevance model", "reranking", "re-ranking", "reranker",
        "scoring function", "search ranking", "recommendation system",
        "recommender", "recommendation systems", "discovery ranking",
        "candidate ranking", "job matching",
    },
    "EVAL_FRAMEWORK": {
        "ndcg", "mrr", "map", "mean average precision", "mean reciprocal rank",
        "precision@k", "recall@k", "offline evaluation", "ranking evaluation",
        "retrieval evaluation", "eval framework", "relevance judgment",
        "click-through rate", "human judgment", "a/b testing",
        "online evaluation", "offline benchmark",
    },
    "PYTHON": {"python", "python3", "python 3"},
    "LLM_RAG": {
        "llm", "large language model", "rag", "retrieval augmented generation",
        "langchain", "llamaindex", "haystack", "fine-tuning", "fine-tune",
        "lora", "qlora", "peft", "gpt", "openai api", "llm fine-tuning",
    },
    "ML_FRAMEWORKS": {
        "pytorch", "tensorflow", "xgboost", "lightgbm", "scikit-learn",
        "hugging face", "huggingface", "transformers", "bert", "mlflow",
        "kubeflow", "feature store", "feature engineering",
    },
}

MUST_CATEGORIES = {"VECTOR_DB", "RETRIEVAL", "EMBEDDINGS", "RANKING", "EVAL_FRAMEWORK", "PYTHON"}
NICE_CATEGORIES = {"LLM_RAG", "ML_FRAMEWORKS"}

EVIDENCE_CLUSTERS = {
    "embedding_retrieval": (1.3, [
        "embedding", "embeddings", "dense retrieval", "embedding-based",
        "bi-encoder", "cross-encoder", "semantic search", "embedding drift",
        "embedding refresh", "index refresh", "sentence-transformers",
        "sentence transformer", "bge", "e5 model", "openai embedding",
        "embedding pipeline", "embedding model",
    ]),
    "vector_infra": (1.2, [
        "vector database", "vector db", "vector store", "vector index",
        "pinecone", "weaviate", "qdrant", "milvus", "faiss",
        "opensearch", "elasticsearch", "approximate nearest neighbor",
        "ann ", "hnsw", "hybrid search", "bm25", "vector search",
    ]),
    "ranking_systems": (1.3, [
        "ranking model", "ranking system", "learning to rank", "learn to rank",
        "ltr", "lambdamart", "xgboost rank", "pointwise", "pairwise",
        "listwise", "relevance model", "reranking", "re-ranking", "reranker",
        "scoring function", "retrieval quality", "search ranking",
        "search relevance", "discovery feed", "recommendation system",
        "recommender", "candidate ranking", "job matching",
    ]),
    "eval_frameworks": (1.1, [
        "ndcg", "mrr", "mean reciprocal rank", "mean average precision",
        "map@", "offline benchmark", "ranking eval", "relevance judgment",
        "click-through data", "human judgment", "offline-to-online",
        "eval framework", "retrieval eval", "precision@", "recall@",
        "a/b test",
    ]),
    "production_deployment": (0.8, [
        "deployed to production", "in production", "live traffic",
        "serving", "production system", "production retrieval",
        "production ranking", "shipped to users", "real users",
        "inference pipeline", "model serving", "shipped",
    ]),
    "candidate_matching": (0.7, [
        "candidate ranking", "job matching", "jd matching", "recruiter",
        "talent intelligence", "resume ranking", "applicant ranking",
    ]),
    "llm_rag": (0.5, [
        "rag", "retrieval augmented", "llm", "large language model",
        "langchain", "llamaindex", "fine-tuning", "fine-tune",
        "lora", "qlora", "peft", "gpt", "openai api",
    ]),
    "ml_engineering": (0.35, [
        "feature engineering", "feature pipeline", "feature store",
        "mlflow", "kubeflow", "ml pipeline", "model training",
        "pytorch", "tensorflow", "xgboost", "lightgbm",
        "scikit-learn", "hugging face", "transformer",
    ]),
}

CONSULTING_COMPANIES = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "hcl", "capgemini", "tech mahindra", "mphasis",
    "hexaware", "mindtree", "l&t infotech", "ltimindtree",
    "persistent", "mastech", "niit", "kpit", "zensar",
    "birlasoft", "cyient", "sonata",
}
TIER_A_COMPANIES = {
    "google", "meta", "microsoft", "amazon", "apple", "netflix",
    "openai", "anthropic", "cohere", "deepmind", "hugging face",
    "databricks", "snowflake", "stripe", "uber", "airbnb",
}
TIER_B_COMPANIES = {
    "flipkart", "swiggy", "zomato", "ola", "razorpay", "phonepe",
    "paytm", "cred", "meesho", "freshworks", "zoho", "sprinklr",
    "unacademy", "byju", "cleartax", "sharechat", "dream11",
    "upgrad", "nykaa", "udaan", "moglix", "mad street den",
}
STRONG_TITLE_MATCH = {
    "ml engineer", "machine learning engineer", "ai engineer",
    "search engineer", "ranking engineer", "retrieval engineer",
    "recommendation systems engineer", "applied scientist",
    "nlp engineer", "research engineer", "information retrieval",
    "data scientist", "applied ml", "applied ai",
}
HARD_BAD_TITLES = {
    "marketing manager", "sales manager", "account manager",
    "hr manager", "human resources", "business development",
    "accountant", "finance manager", "legal",
    "civil engineer", "mechanical engineer", "electrical engineer",
    "graphic designer", "ux designer", "content writer",
    "customer support", "customer service", "supply chain",
    "logistics manager", "teacher", "professor", "doctor", "nurse",
    "project manager", "program manager",
}
SOFT_BAD_TITLES = {
    "frontend engineer", "front-end engineer",
    "android developer", "ios developer", "mobile developer",
    "qa engineer", "quality assurance", "tester",
    "devops engineer", "cloud engineer",
    "java developer", ".net developer", "full stack developer",
    "data engineer",
}
PREFERRED_LOCATIONS = {
    "pune", "noida", "hyderabad", "bangalore", "bengaluru",
    "delhi", "gurgaon", "gurugram", "ncr", "new delhi",
    "faridabad", "greater noida",
}
SENIORITY_RANK = {
    "intern": 0, "junior": 1, "associate": 1, "engineer": 2,
    "senior": 3, "staff": 4, "principal": 5, "lead": 4,
    "manager": 3, "director": 5, "vp": 6, "head": 5,
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))

def _build_full_text(candidate):
    parts = [candidate.get("profile", {}).get("headline", ""),
             candidate.get("profile", {}).get("summary", "")]
    for job in candidate.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
    return " ".join(parts).lower()

def _skill_categories_matched(skill_name):
    n = skill_name.lower().strip()
    return [cat for cat, aliases in SKILL_CATEGORIES.items()
            if n in aliases or any(alias in n for alias in aliases)]


# ─────────────────────────────────────────────────────────────────────────────
# YoE Multiplier
# ─────────────────────────────────────────────────────────────────────────────

def yoe_multiplier(years):
    if   5.0 <= years <= 9.0:  return 1.00
    elif 4.0 <= years < 5.0:   return 0.88
    elif 9.0 < years <= 12.0:  return 0.82
    elif 3.0 <= years < 4.0:   return 0.72
    elif 12.0 < years <= 15.0: return 0.70
    elif years < 3.0:          return 0.58
    else:                      return 0.55


# ─────────────────────────────────────────────────────────────────────────────
# Honeypot Detection
# ─────────────────────────────────────────────────────────────────────────────

def is_honeypot(candidate):
    profile = candidate.get("profile", {})
    skills  = candidate.get("skills", [])
    career  = candidate.get("career_history", [])
    edu     = candidate.get("education", [])
    signals = candidate.get("redrob_signals", {})
    soft    = 0

    # HARD 1: expert + 0 months
    if sum(1 for s in skills
           if s.get("proficiency") == "expert"
           and s.get("duration_months", 1) == 0) >= 2:
        return True

    # HARD 2: YoE > plausible career span
    yoe = profile.get("years_of_experience", 0)
    if career:
        earliest = None
        for job in career:
            try:
                sd = datetime.strptime(job["start_date"], "%Y-%m-%d").date()
                if earliest is None or sd < earliest:
                    earliest = sd
            except (ValueError, KeyError):
                pass
        if earliest:
            max_possible = (REFERENCE_DATE - earliest).days / 365.25
            if yoe > max_possible * 1.5 + 2:
                return True

    # HARD 3: duration mismatch
    impossible = 0
    for job in career:
        try:
            sd     = datetime.strptime(job["start_date"], "%Y-%m-%d").date()
            ed_raw = job.get("end_date")
            ed     = datetime.strptime(ed_raw, "%Y-%m-%d").date() if ed_raw else REFERENCE_DATE
            actual = (ed.year - sd.year) * 12 + (ed.month - sd.month)
            if abs(actual - job.get("duration_months", 0)) > 12:
                impossible += 1
        except (ValueError, KeyError):
            pass
    if impossible >= 2:
        return True

    # HARD 4: metrics out of range
    if signals.get("offer_acceptance_rate", 0) > 1.0:       return True
    if signals.get("interview_completion_rate", 0) > 1.0:   return True

    # HARD 5: mass expert + zero duration
    if (sum(1 for s in skills if s.get("proficiency") == "expert") >= 8 and
            sum(1 for s in skills if s.get("duration_months", 1) == 0) >= 5):
        return True

    # HARD 6: impossible education chronology
    if len(edu) >= 2:
        sorted_edu = sorted(edu, key=lambda e: e.get("start_year", 0))
        for i in range(len(sorted_edu) - 1):
            e1_end   = sorted_edu[i].get("end_year", 9999)
            e2_start = sorted_edu[i + 1].get("start_year", 0)
            e1_deg   = sorted_edu[i].get("degree", "").lower()
            e2_deg   = sorted_edu[i + 1].get("degree", "").lower()
            if e1_end > e2_start + 1:
                is_higher = any(d in e1_deg for d in ["phd","ph.d","master","mtech","msc"])
                is_lower  = any(d in e2_deg for d in ["btech","be ","bsc","bachelor"])
                if is_higher and is_lower:
                    return True

    # SOFT 1: signup > last_active (platform artifact, NOT hard impossibility)
    s  = signals.get("signup_date", "")
    la = signals.get("last_active_date", "")
    if s and la:
        try:
            if (datetime.strptime(s, "%Y-%m-%d").date() >
                    datetime.strptime(la, "%Y-%m-%d").date()):
                soft += 1
        except ValueError:
            pass

    # SOFT 2: ML title + entirely non-ML career history
    current_title = profile.get("current_title", "").lower()
    is_ml_title   = any(kw in current_title for kw in [
        "ml", "machine learning", "ai ", "data sci", "nlp",
        "search", "ranking", "retrieval", "research",
    ])
    if is_ml_title and career:
        ml_title_kw = ["ml ", "machine learning", "ai ", "data scientist", "nlp",
                       "search ", "ranking", "retrieval", "research engineer",
                       "applied scientist", "applied ml"]
        ml_in_history = any(
            any(kw in job.get("title", "").lower() for kw in ml_title_kw)
            for job in career
        )
        all_non_ml = all(
            any(kw in job.get("description", "").lower() for kw in [
                "marketing", "sales", "accounting", "hr ", "civil",
                "mechanical", "electrical", "customer support",
            ])
            for job in career
        )
        if not ml_in_history and all_non_ml:
            soft += 1

    return soft >= 2


# ─────────────────────────────────────────────────────────────────────────────
# Scoring Components
# ─────────────────────────────────────────────────────────────────────────────

def score_description_evidence(candidate):
    text         = _build_full_text(candidate)
    weighted_sum = 0.0
    total_weight = sum(w for w, _ in EVIDENCE_CLUSTERS.values())
    labels       = []
    for name, (weight, terms) in EVIDENCE_CLUSTERS.items():
        n = len([t for t in terms if t in text])
        if   n == 0: cs = 0.00
        elif n == 1: cs = 0.38
        elif n == 2: cs = 0.82
        elif n == 3: cs = 0.95
        else:        cs = 1.00
        weighted_sum += cs * weight
        if n >= 2:
            labels.append(f"{name}({n})")
    raw    = weighted_sum / total_weight
    reason = f"desc: {', '.join(labels[:3]) if labels else 'weak'}"
    return (_clamp(raw), reason)


def score_skills_depth(candidate):
    skills      = candidate.get("skills", [])
    signals     = candidate.get("redrob_signals", {})
    assessments = signals.get("skill_assessment_scores", {})
    if not skills:
        return (0.0, "no skills")

    category_scores = {}
    for s in skills:
        name       = s.get("name", "")
        prof_w     = {"beginner": 0.25, "intermediate": 0.50,
                      "advanced": 0.78, "expert": 1.0}.get(
                      s.get("proficiency", "beginner"), 0.25)
        credibility = (prof_w * 0.40
                       + min(0.30, s.get("endorsements", 0) / 50.0)
                       + min(0.30, s.get("duration_months", 0) / 48.0))
        name_lower = name.lower()
        for ak, av in assessments.items():
            if ak.lower() in name_lower or name_lower in ak.lower():
                credibility += min(0.40, av / 100.0 * 0.40)
                break
        for cat in _skill_categories_matched(name):
            if cat not in category_scores or credibility > category_scores[cat]:
                category_scores[cat] = credibility

    full_text  = _build_full_text(candidate)
    desc_bonus = {}
    for cat, aliases in SKILL_CATEGORIES.items():
        if cat in category_scores:
            continue
        hits = sum(1 for a in aliases if a in full_text)
        if hits >= 2:   desc_bonus[cat] = 0.55
        elif hits == 1: desc_bonus[cat] = 0.25

    must_total = sum(category_scores.get(c, 0.0) for c in MUST_CATEGORIES)
    nice_total = sum(category_scores.get(c, 0.0) for c in NICE_CATEGORIES)
    must_norm  = min(1.0, must_total / 5.0)
    nice_norm  = min(1.0, nice_total / 2.0)
    if desc_bonus:
        must_norm = min(1.0, must_norm + (sum(desc_bonus.get(c,0) for c in MUST_CATEGORIES) / 5.0) * 0.35)
        nice_norm = min(1.0, nice_norm + (sum(desc_bonus.get(c,0) for c in NICE_CATEGORIES) / 2.0) * 0.35)

    final        = must_norm * 0.75 + nice_norm * 0.25
    matched_must = [c for c in MUST_CATEGORIES if c in category_scores]
    reason       = f"{len(matched_must)} must-cats: {', '.join(matched_must[:3])}"
    if assessments:
        reason += f"; {len(assessments)} assessments"
    return (_clamp(final), reason)


def score_title_career(candidate):
    profile       = candidate.get("profile", {})
    career        = candidate.get("career_history", [])
    current_title = profile.get("current_title", "").lower()
    score         = 0.5

    if   any(kw in current_title for kw in STRONG_TITLE_MATCH): score += 0.30
    elif any(kw in current_title for kw in HARD_BAD_TITLES):    score -= 0.45
    elif any(kw in current_title for kw in SOFT_BAD_TITLES):    score -= 0.15

    ml_roles = tier_a = tier_b = 0
    all_consulting = True
    max_tenure     = 0
    all_descs      = ""

    for job in career:
        job_title = job.get("title", "").lower()
        company   = job.get("company", "").lower()
        desc      = job.get("description", "").lower()
        months    = job.get("duration_months", 0)
        all_descs += " " + desc

        if not any(c in company for c in CONSULTING_COMPANIES): all_consulting = False
        if any(c in company for c in TIER_A_COMPANIES): tier_a = 1
        if any(c in company for c in TIER_B_COMPANIES): tier_b = 1
        max_tenure = max(max_tenure, months)

        ml_title_terms = ["ml ", "machine learning", "ai ", "data scientist", "nlp",
                          "search ", "ranking", "recommendation", "retrieval",
                          "research engineer", "applied scientist"]
        ml_desc_terms  = ["embedding", "vector", "retrieval", "ranking model",
                          "recommendation system", "search relevance",
                          "deployed model", "production model"]
        if (any(t in job_title for t in ml_title_terms) or
                any(t in desc for t in ml_desc_terms)):
            ml_roles += 1

    if   ml_roles >= 3: score += 0.20
    elif ml_roles >= 1: score += 0.08
    if   tier_a: score += 0.08
    elif tier_b: score += 0.04

    if all_consulting and len(career) >= 2:
        ownership = any(t in all_descs for t in [
            "owned", "led the", "designed the system", "built and shipped",
            "from scratch", "architected", "launched", "end-to-end ownership",
        ])
        score -= 0.08 if ownership else 0.25

    if max_tenure >= 36: score += 0.05

    prod_hit      = any(t in all_descs for t in [
        "deployed to production", "in production", "live traffic",
        "shipped to users", "real users", "production system",
        "production retrieval", "production ranking",
        "inference pipeline", "model serving", "shipped", "serving live",
    ])
    retrieval_hit = any(t in all_descs for t in [
        "retrieval", "semantic search", "dense retrieval", "hybrid search",
        "embedding retrieval", "vector search", "bm25", "information retrieval",
    ])
    ranking_hit   = any(t in all_descs for t in [
        "ranking model", "ranking system", "learning to rank", "ltr",
        "reranking", "re-ranking", "reranker", "relevance model",
        "scoring function", "recommendation system", "recommender",
        "candidate ranking",
    ])
    if prod_hit and retrieval_hit and ranking_hit: score += 0.10
    elif sum([prod_hit, retrieval_hit, ranking_hit]) == 2: score += 0.04

    if len(career) >= 2:
        def _sen(t):
            return max((r for kw, r in SENIORITY_RANK.items() if kw in t.lower()), default=0)
        sc = sorted(career, key=lambda j: j.get("start_date", ""))
        if _sen(sc[-1].get("title","")) > _sen(sc[0].get("title","")): score += 0.04
        elif _sen(sc[-1].get("title","")) < _sen(sc[0].get("title","")) - 1: score -= 0.03

    reason = f"{ml_roles} ML role(s)"
    if tier_a:   reason += "; Tier-A"
    elif tier_b: reason += "; Tier-B"
    if all_consulting and len(career) >= 2: reason += "; consulting"
    if prod_hit and retrieval_hit and ranking_hit: reason += "; PROD+RET+RANK✓"
    return (_clamp(score), reason)


def score_behavioral(candidate):
    signals = candidate.get("redrob_signals", {})
    score   = 0.5

    if signals.get("open_to_work_flag", False): score += 0.15
    else:                                        score -= 0.05

    days_inactive   = 999
    last_active_str = signals.get("last_active_date", "")
    if last_active_str:
        try:
            last_active   = datetime.strptime(last_active_str, "%Y-%m-%d").date()
            days_inactive = (REFERENCE_DATE - last_active).days
            if   days_inactive <= 7:   score += 0.20
            elif days_inactive <= 30:  score += 0.14
            elif days_inactive <= 60:  score += 0.05
            elif days_inactive <= 90:  score += 0.00
            elif days_inactive <= 180: score -= 0.12
            else:                      score -= 0.28
        except ValueError:
            pass

    rr = signals.get("recruiter_response_rate", 0.5)
    if   rr >= 0.70: score += 0.10
    elif rr >= 0.50: score += 0.05
    elif rr < 0.20:  score -= 0.14

    rt = signals.get("avg_response_time_hours", 48)
    if   rt <= 4:  score += 0.05
    elif rt <= 24: score += 0.02
    elif rt > 72:  score -= 0.05

    icr = signals.get("interview_completion_rate", 0.5)
    if   icr >= 0.80: score += 0.05
    elif icr < 0.40:  score -= 0.08

    score += max(0.0, (signals.get("profile_completeness_score", 50) - 40) / 60) * 0.04

    if signals.get("verified_email") and signals.get("verified_phone"): score += 0.04

    gh = signals.get("github_activity_score", -1)
    if   gh >= 60: score += 0.06
    elif gh >= 30: score += 0.03

    saved = signals.get("saved_by_recruiters_30d", 0)
    if   saved >= 5: score += 0.04
    elif saved >= 2: score += 0.02

    oar = signals.get("offer_acceptance_rate", -1)
    if   oar == -1:   score += 0.01
    elif oar >= 0.70: score += 0.05
    elif oar >= 0.40: score += 0.03
    elif oar >= 0.10: score += 0.01

    apps = signals.get("applications_submitted_30d", 0)
    if   2 <= apps <= 7: score += 0.04
    elif apps >= 8:      score += 0.02
    elif apps == 1:      score += 0.02

    pvr = signals.get("profile_views_received_30d", 0)
    if   pvr >= 100: score += 0.03
    elif pvr >= 50:  score += 0.02
    elif pvr >= 20:  score += 0.01

    sa = signals.get("search_appearance_30d", 0)
    if   sa >= 300: score += 0.02
    elif sa >= 100: score += 0.01

    conn = signals.get("connection_count", 0)
    if   conn >= 500: score += 0.02
    elif conn >= 200: score += 0.01

    total_endorse = signals.get("endorsements_received", 0)
    if   total_endorse >= 100: score += 0.02
    elif total_endorse >= 40:  score += 0.01

    if signals.get("linkedin_connected", False): score += 0.02

    reason_parts = []
    if signals.get("open_to_work_flag"): reason_parts.append("open to work")
    if days_inactive < 999: reason_parts.append(f"active {days_inactive}d ago")
    reason_parts.append(f"{rr:.0%} resp.")
    return (_clamp(score), "; ".join(reason_parts))


def score_location_logistics(candidate):
    profile   = candidate.get("profile", {})
    signals   = candidate.get("redrob_signals", {})
    location  = (profile.get("location", "") + " " +
                 profile.get("country", "")).lower()
    country   = profile.get("country", "").lower()
    notice    = signals.get("notice_period_days", 60)
    willing   = signals.get("willing_to_relocate", False)
    salary    = signals.get("expected_salary_range_inr_lpa", {})
    work_mode = signals.get("preferred_work_mode", "flexible")
    score     = 0.5

    in_preferred = any(loc in location for loc in PREFERRED_LOCATIONS)
    if in_preferred:
        score += 0.28
    elif country in ("india", "in") and willing:
        score += 0.12

    if   notice <= 15:  score += 0.20
    elif notice <= 30:  score += 0.15
    elif notice <= 60:  score += 0.05
    elif notice <= 90:  score -= 0.05
    else:               score -= 0.18

    if work_mode in ("hybrid", "flexible", "onsite"): score += 0.04
    elif work_mode == "remote":                        score -= 0.03

    sal_min = salary.get("min", 0)
    if   20 <= sal_min <= 70: score += 0.04
    elif sal_min > 100:       score -= 0.08

    reason = profile.get("location", "unknown")
    if in_preferred:  reason += " (preferred)"
    elif willing:     reason += " (will relocate)"
    reason += f"; notice {notice}d"
    return (_clamp(score), reason)


def score_education(candidate):
    education = candidate.get("education", [])
    if not education:
        return (0.5, "no edu")
    tier_map  = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.50,
                 "tier_4": 0.30, "unknown": 0.45}
    best_tier = max((tier_map.get(e.get("tier","unknown"), 0.45)
                     for e in education), default=0.45)
    cs_fields = {"computer science", "computer engineering",
                 "information technology", "ai", "machine learning",
                 "data science", "electronics", "mathematics", "statistics"}
    field_match = any(
        any(f in e.get("field_of_study","").lower() for f in cs_fields)
        for e in education
    )
    score      = best_tier * 0.70 + (0.30 if field_match else 0.0)
    tier_label = max((e.get("tier","unknown") for e in education), default="unknown")
    return (_clamp(score), f"edu: {tier_label}")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: Rule-based score + semantic similarity blend
# ─────────────────────────────────────────────────────────────────────────────

WEIGHTS = {
    "description":  0.30,
    "skills":       0.22,
    "title_career": 0.20,
    "behavioral":   0.18,
    "logistics":    0.07,
    "education":    0.03,
}

RULE_WEIGHT             = 0.75
SEMANTIC_WEIGHT         = 0.25
SEMANTIC_GUARD          = 0.35   # rule score below this → ignore semantic


def stage1_score(candidate, semantic_scores):
    de_s, de_r = score_description_evidence(candidate)
    sk_s, sk_r = score_skills_depth(candidate)
    tc_s, tc_r = score_title_career(candidate)
    bh_s, bh_r = score_behavioral(candidate)
    lo_s, lo_r = score_location_logistics(candidate)
    ed_s, ed_r = score_education(candidate)

    rule_score = (
        de_s * WEIGHTS["description"]  +
        sk_s * WEIGHTS["skills"]       +
        tc_s * WEIGHTS["title_career"] +
        bh_s * WEIGHTS["behavioral"]   +
        lo_s * WEIGHTS["logistics"]    +
        ed_s * WEIGHTS["education"]
    )

    cid      = candidate.get("candidate_id", "")
    sem      = semantic_scores.get(cid, -1.0)
    use_sem  = (sem >= 0 and rule_score >= SEMANTIC_GUARD)
    blended  = (rule_score * RULE_WEIGHT + sem * SEMANTIC_WEIGHT
                if use_sem else rule_score)

    yoe   = candidate.get("profile", {}).get("years_of_experience", 5.0)
    yoe_m = yoe_multiplier(yoe)

    country = candidate.get("profile", {}).get("country", "").lower()
    willing = candidate.get("redrob_signals", {}).get("willing_to_relocate", False)
    if   country in ("india", "in"): india_m = 1.00
    elif willing:                    india_m = 0.92
    else:                            india_m = 0.82

    notice   = candidate.get("redrob_signals", {}).get("notice_period_days", 60)
    notice_m = 0.92 if notice > 90 else 1.00

    final = blended * yoe_m * india_m * notice_m

    # Store component scores for reasoning later
    meta = {
        "rule":  round(rule_score, 4),
        "sem":   round(sem, 4) if use_sem else None,
        "de_r":  de_r, "tc_r": tc_r, "bh_r": bh_r, "lo_r": lo_r,
    }
    return (final, meta)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: Cross-encoder reranker
# ─────────────────────────────────────────────────────────────────────────────

def build_candidate_text_for_reranker(candidate):
    """
    Build a rich text representation for the cross-encoder.
    The cross-encoder reads JD and candidate text TOGETHER and outputs
    a relevance score — this is more powerful than cosine similarity
    because it captures interaction between JD and candidate.
    """
    p       = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    parts   = []

    parts.append(f"Title: {p.get('current_title', '')}")
    parts.append(f"Company: {p.get('current_company', '')}")
    parts.append(f"Experience: {p.get('years_of_experience', 0)} years")
    parts.append(f"Summary: {p.get('summary', '')[:300]}")

    for job in candidate.get("career_history", [])[:3]:
        parts.append(f"Role: {job.get('title','')} at {job.get('company','')}")
        parts.append(job.get("description", "")[:200])

    skill_names = [s.get("name","") for s in candidate.get("skills", [])[:10]]
    parts.append(f"Skills: {', '.join(skill_names)}")

    return " | ".join(parts)


def download_reranker():
    """
    Download and cache the cross-encoder model locally.
    Run this ONCE before the competition (requires internet).
    Model: cross-encoder/ms-marco-MiniLM-L-6-v2
      - 66MB
      - Fine-tuned on MS-MARCO passage relevance
      - Excellent at judging relevance between a query (JD) and document (candidate)
      - CPU inference: ~300ms per candidate → 300 candidates in ~90 seconds
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        print("ERROR: sentence-transformers not installed.", file=sys.stderr)
        print("Run: pip install sentence-transformers", file=sys.stderr)
        sys.exit(1)

    print("Downloading cross-encoder model (~66MB)...", file=sys.stderr)
    Path(RERANKER_PATH).mkdir(parents=True, exist_ok=True)
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2",
                         cache_folder=RERANKER_PATH)
    # Warm up with dummy pair to confirm it works
    _ = model.predict([("test query", "test document")])
    print(f"Cross-encoder cached to: {RERANKER_PATH}", file=sys.stderr)
    print("Ready for offline use.", file=sys.stderr)


def rerank_top_n(candidates_pool, top_n=100):
    """
    Run cross-encoder on the pool of candidates.
    Returns list of (candidate, reranker_score) sorted by score desc.

    The cross-encoder reads [JD, candidate_text] as a pair and outputs
    a single relevance score. Unlike bi-encoders, it attends to both
    texts simultaneously — much more accurate for relevance judgment.
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        print("WARNING: sentence-transformers not installed. Skipping reranker.",
              file=sys.stderr)
        return [(c, 0.0) for c in candidates_pool]

    reranker_model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Load from local cache if available, else from HuggingFace
    if Path(RERANKER_PATH).exists():
        print(f"Loading cross-encoder from cache: {RERANKER_PATH}", file=sys.stderr)
        model = CrossEncoder(reranker_model_name, cache_folder=RERANKER_PATH)
    else:
        print("WARNING: No cached model found. Downloading now (needs internet).",
              file=sys.stderr)
        print("Next time run: python rank_v8.py --download-reranker", file=sys.stderr)
        model = CrossEncoder(reranker_model_name)

    print(f"Reranking {len(candidates_pool)} candidates with cross-encoder...",
          file=sys.stderr)

    pairs = [
        (JD_TEXT, build_candidate_text_for_reranker(c))
        for c in candidates_pool
    ]

    # Batch prediction — runs entirely on CPU, no API calls
    scores = model.predict(pairs, batch_size=32, show_progress_bar=True)

    ranked = sorted(zip(candidates_pool, scores.tolist()),
                    key=lambda x: -x[1])
    return ranked[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# Precompute bi-encoder embeddings (offline step)
# ─────────────────────────────────────────────────────────────────────────────

def precompute_embeddings(candidates):
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
    except ImportError:
        print("ERROR: sentence-transformers not installed.", file=sys.stderr)
        print("Run: pip install sentence-transformers numpy", file=sys.stderr)
        sys.exit(1)

    print("Loading bi-encoder: all-MiniLM-L6-v2 (~80MB)...", file=sys.stderr)
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Encoding JD...", file=sys.stderr)
    jd_vec = model.encode(JD_TEXT, normalize_embeddings=True)

    print(f"Encoding {len(candidates):,} candidates...", file=sys.stderr)
    ids   = [c["candidate_id"] for c in candidates]
    texts = [_build_full_text(c) for c in candidates]

    BATCH    = 512
    all_vecs = []
    for i in range(0, len(texts), BATCH):
        vecs = model.encode(texts[i: i + BATCH],
                            normalize_embeddings=True,
                            show_progress_bar=False)
        all_vecs.append(vecs)
        if (i // BATCH) % 10 == 0:
            print(f"  {min(i+BATCH, len(texts)):,} / {len(texts):,}", file=sys.stderr)

    all_vecs = np.vstack(all_vecs)
    sims     = all_vecs @ jd_vec   # cosine sim (L2-normalized)

    Path(EMBEDDINGS_PATH).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EMBEDDINGS_PATH,
                        ids=np.array(ids), sims=sims.astype(np.float32))
    print(f"Saved to: {EMBEDDINGS_PATH}", file=sys.stderr)
    print(f"Similarity range: {sims.min():.4f} – {sims.max():.4f}", file=sys.stderr)


def load_semantic_scores():
    try:
        import numpy as np
    except ImportError:
        return {}

    path = Path(EMBEDDINGS_PATH)
    if not path.exists():
        return {}

    data = np.load(path, allow_pickle=False)
    ids  = data["ids"]
    sims = data["sims"].astype(float)

    # Min-max normalize to [0, 1]
    s_min, s_max = sims.min(), sims.max()
    if s_max > s_min:
        sims = (sims - s_min) / (s_max - s_min)
    else:
        sims = sims * 0.0 + 0.5

    return dict(zip(ids.tolist(), sims.tolist()))


# ─────────────────────────────────────────────────────────────────────────────
# Build final reasoning string
# ─────────────────────────────────────────────────────────────────────────────

def build_reasoning(candidate, meta, reranker_score=None):
    profile    = candidate.get("profile", {})
    skills     = candidate.get("skills", [])
    top_skills = [
        s["name"] for s in sorted(
            skills,
            key=lambda x: ({"expert":4,"advanced":3,"intermediate":2,"beginner":1}.get(
                x.get("proficiency","beginner"),1), x.get("endorsements",0)),
            reverse=True,
        )[:4]
    ]
    yoe     = profile.get("years_of_experience", 0)
    sem_tag = f"; sem:{meta['sem']:.2f}" if meta.get("sem") is not None else ""
    rer_tag = f"; reranker:{reranker_score:.3f}" if reranker_score is not None else ""

    reasoning = (
        f"{yoe:.0f}yr {profile.get('current_title','?')} "
        f"@ {profile.get('current_company','?')}; "
        f"{meta['de_r']}; {meta['tc_r']}; "
        f"skills: {', '.join(top_skills[:3])}; "
        f"{meta['bh_r']}; {meta['lo_r']}"
        f"{sem_tag}{rer_tag}"
    )
    if reranker_score is not None and reranker_score > 2:
        reasoning += "; neural_match✓"
    if len(reasoning) > 300:
        reasoning = reasoning[:297] + "..."
    return reasoning


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_candidates(path):
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    elif p.suffix == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    elif p.suffix == ".json":
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else [data]
    raise ValueError(f"Unsupported: {p.suffix}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates",        default=None)
    parser.add_argument("--out",               default=None)
    parser.add_argument("--precompute",        action="store_true",
                        help="Precompute bi-encoder embeddings (offline step 1)")
    parser.add_argument("--download-reranker", action="store_true",
                        help="Download cross-encoder model (offline step 2)")
    parser.add_argument("--no-rerank",         action="store_true",
                        help="Skip cross-encoder reranker (use stage 1 only)")
    parser.add_argument("--pool-size",         type=int, default=STAGE1_POOL_SIZE,
                        help="Candidates passed to reranker (default 300)")
    parser.add_argument("--top-n",             type=int, default=100)
    args = parser.parse_args()

    # ── Offline step: download cross-encoder ─────────────────────────────────
    if args.download_reranker:
        download_reranker()
        return

    if not args.candidates:
        parser.error("--candidates is required")

    print(f"Loading: {args.candidates}", file=sys.stderr)
    candidates = load_candidates(args.candidates)
    print(f"Loaded {len(candidates):,} candidates", file=sys.stderr)

    # ── Offline step: precompute bi-encoder embeddings ───────────────────────
    if args.precompute:
        precompute_embeddings(candidates)
        print("Done. Now run without --precompute to rank.", file=sys.stderr)
        return

    if not args.out:
        parser.error("--out is required for ranking")

    # ── Load semantic scores ──────────────────────────────────────────────────
    semantic_scores = load_semantic_scores()
    if semantic_scores:
        print(f"Loaded semantic scores for {len(semantic_scores):,} candidates",
              file=sys.stderr)
    else:
        print("No embeddings cache — running without semantic similarity.",
              file=sys.stderr)

    # ── Honeypot filter ───────────────────────────────────────────────────────
    print("Honeypot detection...", file=sys.stderr)
    clean, honeypots = [], 0
    for c in candidates:
        if is_honeypot(c): honeypots += 1
        else:              clean.append(c)
    print(f"Removed {honeypots} honeypots. {len(clean):,} remain.", file=sys.stderr)

    # ── Stage 1: Score all candidates ────────────────────────────────────────
    print(f"Stage 1: Scoring {len(clean):,} candidates...", file=sys.stderr)
    scored = []
    for c in clean:
        cid = c.get("candidate_id", "")
        if not cid:
            continue
        s1_score, meta = stage1_score(c, semantic_scores)
        scored.append((c, s1_score, meta))

    scored.sort(key=lambda x: -x[1])
    pool = [item[0] for item in scored[:args.pool_size]]
    pool_meta = {item[0]["candidate_id"]: (item[1], item[2])
                 for item in scored[:args.pool_size]}
    print(f"Stage 1 complete. Top {len(pool)} passed to reranker.", file=sys.stderr)
    print(f"Stage 1 score range: {scored[min(args.pool_size-1,len(scored)-1)][1]:.4f}"
          f" – {scored[0][1]:.4f}", file=sys.stderr)

    # ── Stage 2: Cross-encoder reranker ──────────────────────────────────────
    if args.no_rerank:
        print("Skipping reranker (--no-rerank).", file=sys.stderr)
        final_ranked = [(c, 0.0) for c in pool[:args.top_n]]
        use_reranker_score = False
    else:
        reranked = rerank_top_n(pool, top_n=len(pool))
        import math
        combined = []
        for c, rer_score in reranked:
            cid = c["candidate_id"]
            s1_score, meta = pool_meta[cid]
            norm_rer = 1.0 / (1.0 + math.exp(-rer_score / 3.0))
            gap = abs(norm_rer - s1_score)
            rer_weight = 0.15
            if gap > 0.35:
                rer_weight = 0.05
            final_score = (
                s1_score * (1.0 - rer_weight)
                + norm_rer * rer_weight
            )
            combined.append(
                (c, rer_score, final_score)
            )
        combined.sort(
            key=lambda x: -x[2]
        )
        final_ranked = combined[:args.top_n]
        use_reranker_score = True

    # ── Write CSV ─────────────────────────────────────────────────────────────
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (c, rer_score, final_score) in enumerate(final_ranked, start=1):
            cid            = c["candidate_id"]
            s1_score, meta = pool_meta[cid]

            if not use_reranker_score:
                final_score = s1_score
            
            reasoning = build_reasoning(
                c, meta,
                reranker_score=rer_score if use_reranker_score else None
            )
            writer.writerow([cid, rank, f"{final_score:.6f}", reasoning])

    print(f"Written: {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
