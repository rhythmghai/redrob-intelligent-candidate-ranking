# Redrob Intelligent Candidate Ranking System

## Overview

This project implements a production-style AI recruiter system capable of ranking 100,000 candidate profiles against a complex Job Description.

The system combines:

* Multi-signal candidate evaluation
* Behavioral signal analysis
* Semantic retrieval
* Neural reranking
* Explainable ranking decisions
* Honeypot detection

## Architecture

100K Candidate Profiles

↓ Honeypot Detection

↓ Feature Engineering

↓ Rule-Based Multi-Signal Ranking

↓ Semantic Similarity Retrieval (Sentence Transformers)

↓ Top-500 Candidate Retrieval

↓ Cross-Encoder Neural Re-ranking

↓ Confidence-Aware Score Fusion

↓ Final Top-100 Ranked Candidates

## Key Signals Used

### Candidate Quality

* Skills
* Career history
* Production experience
* Retrieval & ranking expertise
* Learning-to-rank systems

### Behavioral Signals

* Recruiter response rate
* Offer acceptance rate
* Open-to-work status
* Activity recency
* Profile completeness

### Logistics

* Notice period
* Relocation willingness
* Location compatibility

## Neural Ranking Layer

### Stage 1 Retrieval

Model:
all-MiniLM-L6-v2

Purpose:
Generate semantic similarity scores for all candidates.

### Stage 2 Re-ranking

Model:
cross-encoder/ms-marco-MiniLM-L-6-v2

Purpose:
Jointly encode Job Description and Candidate Profile to estimate relevance.

## Robustness

The system includes:

* Honeypot profile detection
* Timeline consistency validation
* Education chronology checks
* Experience plausibility checks
* Suspicious profile filtering

## Running

Precompute embeddings:

python3 rank.py --precompute --candidates candidates.jsonl

Download reranker:

python3 rank.py --download-reranker

Generate rankings:

python3 rank.py --candidates candidates.jsonl --out submission.csv

## Technologies

* Python
* Sentence Transformers
* Cross Encoder Reranking
* NumPy
* JSONL Processing
* Information Retrieval
* Learning-to-Rank Concepts

## Runtime

Designed for 100,000 candidate profiles while remaining within hackathon runtime constraints.
