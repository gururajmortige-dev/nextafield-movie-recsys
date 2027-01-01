# Day 4: Problem Statement Study & Project Selection

**Intern:** Gururaj Channappa Mortigi  
**Intern ID:** NAI122601026  
**Cohort:** Next Afield Technologies — December 2026 AI/ML Cohort (Day 4 of 66)  
**Date:** January 1, 2027

## Selected Primary & Capstone Project
**Hybrid Movie Recommendation Engine (MovieLens-100K)**

## Problem Statement
Users on streaming platforms face catalog overload and cold-start limitations when relying solely on popularity lists or single-paradigm collaborative filtering. Pure matrix factorization struggles with sparse ratings and semantic metadata, while brute-force similarity scoring does not scale cleanly for low-latency serving.

## Core Objectives & Deliverables
- **Data & Baseline (Mini-Project Scope):** Perform MovieLens-100K EDA (`src/step1_eda.py`) and benchmark Collaborative Filtering baselines (`src/step2_cf.py`).
- **Neural Retrieval (Capstone Scope):** Train Two-Tower Neural Collaborative Filtering representations (`src/step3_ncf.py`) and fuse them with content/item vectors into a FAISS index (`src/step4_hybrid_faiss.py`).
- **Serving & UI:** Expose `/health`, `/recommend/{user_id}`, and `/metrics` via FastAPI (`src/api.py`), containerized with `Dockerfile`, paired with an interactive Streamlit dashboard (`app.py`).

## Success Criteria & Evaluation Plan
- **Ranking Quality:** Compare baseline CF vs. Two-Tower NCF and hybrid FAISS retrieval using offline ranking/error metrics saved under `outputs/eda_reports/`.
- **Latency & Reliability:** Return Top-K recommendations reliably from the FastAPI service and render them cleanly in `app.py`.
- **Reproducibility:** Keep setup instructions, API docs, and module notes (`docs/module1_notes.md`, `README.md`) synchronized on GitHub.
