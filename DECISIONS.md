# Architecture Decisions
## Sports Nutrition RAG Pipeline — Carson Dodd

These are the actual tradeoffs I worked through building this. Not justifications after the fact — decisions I made while building and why.

---

### 1. Embeddings: sentence-transformers, not OpenAI

I went with `all-MiniLM-L6-v2` running locally instead of OpenAI's embedding API.

The cost argument is a red herring at this scale — embedding 938 chunks with OpenAI costs about two cents. The real reason is dependency count. If I use OpenAI for embeddings and Anthropic for generation, the pipeline breaks if either API is down. Running embeddings locally means only the generation step needs a network call. The model is 80MB, loads in under a second, and benchmarks well on semantic similarity.

The honest tradeoff: OpenAI's embeddings are probably better on niche scientific vocabulary like "mTORC1 signaling" or "Nrf2 pathway." If I saw retrieval precision drop on highly technical queries, I'd switch. Haven't seen that yet.

---

### 2. Vector store: FAISS, not Pinecone

At 938 vectors, FAISS loads in under 2 seconds with zero infrastructure. Pinecone adds real value — metadata filtering, horizontal scale, multi-user access — but none of that matters until the corpus is larger or multiple people are querying at once.

I'd migrate to Pinecone when the index crosses ~500K vectors or when I need to serve concurrent users with latency requirements. Not yet.

One thing I like about FAISS: the index is a local file. Clone the repo, run `demo.py --build`, and everything works. No API keys, no dashboards, no surprise bills.

---

### 3. Chunk size: 1000 tokens, 200 overlap

I tested smaller chunks (256-512 tokens) first. The retrieval precision was better — each chunk was about one idea — but the answers were worse because the LLM kept getting findings without the methodology that explained them. Scientific writing doesn't work like blog posts. The result in paragraph 3 often depends on the setup in paragraph 1.

At 1000 tokens, chunks usually contain a complete finding plus enough context to interpret it. The 200-token overlap (20%) handles the boundary cases where an argument spans two chunks.

The ceiling concern: 8 chunks × 1000 tokens = 8000 tokens of context, which fits comfortably in Claude's window. If I pushed chunks larger and returned more of them, I'd start hitting limits.

---

### 4. Retrieval: k=8, no score threshold

The default k=5 kept returning multiple chunks from the same paper. Bumping to k=8 reliably surfaces content from 3+ distinct sources, which makes the answers more credible and harder to game with one paper's framing.

I tried score thresholding (cosine similarity > 0.3) but it caused problems with a small corpus — some valid queries came back empty because the threshold was too aggressive. With more papers in the index, thresholding would probably help. For now, returning all top-8 and letting Claude synthesize is the right call.

---

### 5. LLM: Anthropic Claude, not OpenAI GPT

I already had Anthropic API access and have built with it across other projects. That's the main reason.

The practical case: Claude's system prompt handling is clean, and the instruction to "cite sources and refuse to speculate" is followed more consistently than I'd expected. For a research Q&A tool where hallucination is the main failure mode, that matters.

---

### 6. What I'd do differently at scale

- Replace FAISS with Pinecone and add metadata filters (by topic, year, study type)
- Add a retrieval eval pipeline — right now I'm eyeballing answer quality, which doesn't scale
- Expand the corpus significantly; 12 papers is thin for production
- Add streaming responses so the UI feels faster even when generation takes 10+ seconds