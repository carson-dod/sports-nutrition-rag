"""
demo.py — Sports Nutrition RAG Pipeline
----------------------------------------
First run:   python demo.py --build
Query:       python demo.py --query "How much protein do I need to build muscle?"
All demos:   python demo.py --demo
"""

import os
import sys
import argparse
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(__file__))
from src.rag_pipeline import NutritionRAGPipeline, RAGConfig

# PubMed articles on your 4 topics
RESEARCH_URLS = [
    # Protein & muscle synthesis
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC5828430/",  # Protein intake meta-analysis
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6566799/",  # Leucine & MPS
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6279907/",  # Post-workout nutrition
    # Fiber & gut health
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC5783752/",  # Gut microbiome & health
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6041804/",  # Dietary fiber review
    # Clean ingredients & inflammation
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC7607993/",  # Sulforaphane & inflammation
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6770193/",  # Ultra-processed food & health
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6121028/",  # Whole foods vs processed inflammation
    # Sleep & recovery
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC4445839/",  # Sleep deprivation & testosterone
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC3678640/",  # Sleep & muscle recovery
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC5749041/",  # Sleep extension & athletic performance
    # Training adaptation
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC5214805/",  # Rest periods & hypertrophy
]

DEMO_QUERIES = [
    "How much protein per kg of bodyweight maximizes muscle protein synthesis?",
    "What does the research say about dietary fiber and gut microbiome diversity?",
    "How do ultra-processed foods affect inflammation markers?",
    "What is the optimal post-workout nutrition window for muscle recovery?",
    "How does sleep quality affect muscle growth and recovery?",
]


def print_result(q: str, result: dict) -> None:
    print("\n" + "=" * 65)
    print(f"Q: {q}")
    print("-" * 65)
    print(result["answer"])
    print(f"\n⏱  {result['latency_ms']}ms | 📄 {len(result['sources'])} sources retrieved")
    for i, s in enumerate(result["sources"], 1):
        print(f"  [{i}] {s['source']}")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Sports Nutrition RAG Pipeline")
    parser.add_argument("--build", action="store_true", help="Scrape PubMed and build FAISS index")
    parser.add_argument("--query", type=str, help="Ask a single question")
    parser.add_argument("--demo", action="store_true", help="Run all demo queries")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("❌ ANTHROPIC_API_KEY not set. Add it to a .env file.")
        sys.exit(1)

    pipeline = NutritionRAGPipeline(RAGConfig())

    if args.build:
        print("\n🔨 Scraping PubMed research articles...\n")
        pipeline.build(data_dir="data/papers", urls=RESEARCH_URLS)
        print("\n✅ Index built. Run: python demo.py --demo\n")

    elif args.query:
        pipeline.load_index()
        result = pipeline.query(args.query)
        print_result(args.query, result)

    elif args.demo:
        pipeline.load_index()
        for q in DEMO_QUERIES:
            result = pipeline.query(q)
            print_result(q, result)

    else:
        parser.print_help()
        print("\nQuick start:")
        print("  1. Add ANTHROPIC_API_KEY=sk-ant-... to a .env file")
        print("  2. python demo.py --build")
        print("  3. python demo.py --demo")


if __name__ == "__main__":
    main()