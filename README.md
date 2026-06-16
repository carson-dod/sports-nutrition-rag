# Sports Nutrition & Body Composition RAG Pipeline
**Live Demo:** [sports-nutrition-rag.streamlit.app](https://sports-nutrition-rag.streamlit.app)

**Author:** Carson Dod | Systems Engineering, UVA '27  
**Stack:** Python · LangChain · FAISS · sentence-transformers · Anthropic Claude · Streamlit  
**Domain:** Protein synthesis, fiber & gut health, clean ingredients, training & recovery  

---

## The Problem

The sports nutrition space is flooded with bro-science, supplement marketing, and contradictory advice. Finding what peer-reviewed research actually says about protein intake, carb timing, or fiber's role in gut health requires hours of digging through PubMed — most people just trust influencers instead.

## The Solution

A RAG pipeline that ingests peer-reviewed sports nutrition and exercise science research, indexes it as dense vector embeddings, and answers questions grounded strictly in the source documents — with citations. No marketing, no opinions, just what the research actually says.

## Architecture

```
PubMed Research Articles (12 papers, 938 chunks)
       ↓
RecursiveCharacterTextSplitter (1000 tokens, 200 overlap)
       ↓
sentence-transformers all-MiniLM-L6-v2 → FAISS vector index (local, free)
       ↓
Cosine similarity retrieval (top-8 chunks)
       ↓
Anthropic Claude grounded response with source citations
       ↓
Streamlit chat UI with study type badges and credibility metadata
```

## Before / After

| | Before | After |
|---|---|---|
| Research question | 4–6 hours reading PubMed | < 30 seconds |
| Source coverage | Limited by reading speed | Entire indexed corpus |
| Citations | Manual, error-prone | Automatic, chunk-level |
| Risk of bro-science | High | Zero — grounded in papers only |

## Topics Covered

- Protein synthesis and optimal intake for hypertrophy
- Dietary fiber and gut microbiome health
- Clean vs. ultra-processed ingredients and inflammation markers
- Training adaptation and recovery nutrition
- Sleep and hormonal health (testosterone, cortisol)
- Sulforaphane and Nrf2 pathway activation

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Add your Anthropic key
cp .env.example .env
# Edit .env and add your key

# Build index (scrapes PubMed articles)
python demo.py --build

# Query via CLI
python demo.py --query "How much protein per kg maximizes muscle protein synthesis?"

# Launch Streamlit UI
python -m streamlit run app.py
```

## Example Output

```
Q: How does sleep deprivation affect testosterone?

Just one week of sleep restriction to 5 hours per night reduced daytime 
testosterone by 10–15% in young healthy men — equivalent to 10+ years 
of normal aging. [Leproult & Van Cauter, JAMA 2011 | PMC4445839]

⏱ 1.3s | 📄 3 sources retrieved
```

## Key Design Decisions

- **sentence-transformers over OpenAI embeddings:** Free, runs locally, no additional API cost
- **Chunk overlap (200 tokens):** Prevents context loss at boundaries — critical for dense scientific text
- **Temperature 0:** Deterministic output for factual Q&A
- **top-k=8 retrieval:** Ensures 3+ distinct papers surface per answer
- **FAISS over Pinecone:** Local index loads in <2s; swap to Pinecone when scaling beyond ~500K vectors

## Scaling Path

| Phase | Stack |