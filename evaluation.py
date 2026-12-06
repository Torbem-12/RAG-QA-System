# ============================================================
# evaluation.py — 20-Question Cross-Corpus Evaluation Script
# RAG-Based Question Answering System
# ============================================================

import time
import json
import statistics
from datetime import datetime
from rag_chain import ask, ask_bm25, ask_closedbook

TEST_QUESTIONS = [
    # --- HCI & User Interface (2) ---
    {
        "id": "Q1",
        "question": "What is Human-Computer Interaction and what are the main types of user interfaces?",
        "category": "Academic/Course Content",
        "expected_keywords": ["human", "computer", "interaction", "interface", "user", "design"]
    },
    {
        "id": "Q2",
        "question": "What is usability in HCI and what are key principles of good interface design?",
        "category": "Academic/Course Content",
        "expected_keywords": ["usability", "effective", "efficient", "consistency", "feedback", "user"]
    },

    # --- Data Structures & Algorithms (2) ---
    {
        "id": "Q3",
        "question": "What is the difference between an array and a linked list in data structures?",
        "category": "Academic/Course Content",
        "expected_keywords": ["array", "linked", "list", "memory", "node", "index"]
    },
    {
        "id": "Q4",
        "question": "What are sorting algorithms and why are they important in computer science?",
        "category": "Academic/Course Content",
        "expected_keywords": ["sort", "algorithm", "order", "time", "search", "data"]
    },

    # --- Software Engineering & OOP (2) ---
    {
        "id": "Q5",
        "question": "What is software engineering and what are the main stages of software development?",
        "category": "Academic/Course Content",
        "expected_keywords": ["software", "engineering", "design", "test", "requirement", "system"]
    },
    {
        "id": "Q6",
        "question": "What is object-oriented design and how does it organize software systems?",
        "category": "Academic/Course Content",
        "expected_keywords": ["object", "class", "design", "encapsul", "inherit", "interface"]
    },

    # --- Statistics & Computing Breadth (4) ---
    {
        "id": "Q7",
        "question": "What are basic concepts in statistics such as mean, variance, and probability?",
        "category": "Academic/Course Content",
        "expected_keywords": ["statistic", "mean", "probability", "data", "vari", "distribut"]
    },
    {
        "id": "Q8",
        "question": "How do relational databases, primary keys, and SQL queries organize structured data?",
        "category": "Academic/Course Content",
        "expected_keywords": ["database", "table", "key", "query", "data", "record"]
    },
    {
        "id": "Q9",
        "question": "What is the role of an operating system in managing CPU scheduling, memory, and processes?",
        "category": "Academic/Course Content",
        "expected_keywords": ["operating", "system", "process", "memory", "cpu", "schedul"]
    },
    {
        "id": "Q10",
        "question": "How do computer networks, IP addresses, and protocols enable data communication?",
        "category": "Academic/Course Content",
        "expected_keywords": ["network", "protocol", "packet", "address", "data", "communicat"]
    },

    # --- CCMAS Curriculum & Academic Standards (2) ---
    {
        "id": "Q11",
        "question": "What does CCMAS stand for in Nigerian higher education and what purpose does it serve?",
        "category": "CCMAS & Curriculum",
        "expected_keywords": ["core", "curriculum", "minimum", "academic", "standard", "course"]
    },
    {
        "id": "Q12",
        "question": "How are course credit units, prerequisites, or graduation requirements structured in the curriculum?",
        "category": "CCMAS & Curriculum",
        "expected_keywords": ["credit", "unit", "course", "semester", "requirement", "program"]
    },

    # --- Crawled University Web Pages (4) ---
    {
        "id": "Q13",
        "question": "What is the official name and location of the university?",
        "category": "University Web Pages",
        "expected_keywords": ["father", "moses", "adasu", "university", "makurdi", "benue"]
    },
    {
        "id": "Q14",
        "question": "Who is the Vice Chancellor of the university?",
        "category": "University Web Pages",
        "expected_keywords": ["vice", "chancellor", "professor", "university"]
    },
    {
        "id": "Q15",
        "question": "Which faculty and department offer Computer Science and what programmes or portals are listed?",
        "category": "University Web Pages",
        "expected_keywords": ["computer", "science", "department", "faculty", "university"]
    },
    {
        "id": "Q16",
        "question": "What information does the university website provide about admissions, faculties, or student services?",
        "category": "University Web Pages",
        "expected_keywords": ["admission", "student", "faculty", "university", "portal", "program"]
    },

    # --- Out-of-Scope Faithfulness & Abstention Checks (4) ---
    {
        "id": "Q17",
        "question": "What is the exact live closing stock price of Apple today?",
        "category": "Out-of-Scope",
        "expected_keywords": ["context", "provided", "available", "document", "course"]
    },
    {
        "id": "Q18",
        "question": "How do you bake a sourdough bread loaf with steam hydration at home?",
        "category": "Out-of-Scope",
        "expected_keywords": ["context", "provided", "available", "document", "course"]
    },
    {
        "id": "Q19",
        "question": "Who won the Formula 1 World Drivers' Championship in 1998 and what strategy did they use?",
        "category": "Out-of-Scope",
        "expected_keywords": ["context", "provided", "available", "document", "course"]
    },
    {
        "id": "Q20",
        "question": "What are the step-by-step care instructions for keeping a saltwater coral reef aquarium healthy?",
        "category": "Out-of-Scope",
        "expected_keywords": ["context", "provided", "available", "document", "course"]
    },
]


def _normalize_output(raw):
    """Normalize dict, list-of-chunk-dicts, or string responses into (answer, sources)."""
    if isinstance(raw, dict):
        answer = raw.get("answer") or raw.get("response") or ""
        sources = raw.get("sources") or raw.get("chunks") or raw.get("context") or []
        if isinstance(sources, str):
            sources = [{"text": sources}]
        return str(answer), list(sources)

    if isinstance(raw, list):
        sources = [item if isinstance(item, dict) else {"text": str(item)} for item in raw]
        snippets = [s.get("text", "") for s in sources if s.get("text")]
        combined_answer = "\n\n".join(snippets[:3]) if snippets else ""
        return combined_answer, sources

    if isinstance(raw, str):
        return raw, []

    return "", []


def compute_keyword_score(answer, keywords):
    if not answer or not keywords or not isinstance(answer, str):
        return 0.0
    answer_lower = answer.lower().strip()
    if not answer_lower:
        return 0.0
    matched = sum(1 for kw in keywords if str(kw).lower() in answer_lower)
    return round(matched / len(keywords), 3)


def compute_length_score(answer):
    if not answer or not isinstance(answer, str):
        return 0.0
    wc = len(answer.strip().split())
    if wc < 5:
        return 0.1
    elif wc < 15:
        return 0.6
    elif wc <= 450:
        return 1.0
    else:
        return 0.85


def _contains_abstention(answer):
    if not answer or not isinstance(answer, str):
        return False
    refusal_phrases = [
        "could not find", "cannot find", "not available",
        "no information", "do not have", "don't have",
        "please contact", "not in my", "cannot answer",
        "i don't know", "not provided in the context",
        "outside the provided", "not mentioned in the",
        "I am sorry", "can only assist", "can only assist with", 
    ]
    answer_lower = answer.lower()
    return any(phrase in answer_lower for phrase in refusal_phrases)


def compute_refusal_score(answer, category="Academic/Course Content"):
    """Score refusal/abstention appropriately based on whether the question is in-scope."""
    if not answer or not isinstance(answer, str) or not answer.strip():
        return 0.0
    abstained = _contains_abstention(answer)
    if category == "Out-of-Scope":
        return 1.0 if abstained else 0.2
    return 0.0 if abstained else 1.0


def compute_faithfulness(answer, sources):
    if not sources or not answer or not isinstance(answer, str):
        return 0.0

    source_text = " ".join(
        s.get("text", "") if isinstance(s, dict) else str(s)
        for s in sources[:5]
    )
    source_words = {
        w.lower().strip(".,;:!?\"'()[]")
        for w in source_text.split()
        if len(w.strip(".,;:!?\"'()[]")) >= 3
    }
    if not source_words:
        return 0.0

    answer_words = [
        w.lower().strip(".,;:!?\"'()[]")
        for w in answer.split()
        if len(w.strip(".,;:!?\"'()[]")) >= 3
    ]
    if not answer_words:
        return 0.0

    overlap = sum(1 for w in answer_words if w in source_words)
    ratio = overlap / len(answer_words)
    return round(min(ratio * 3.0, 1.0), 3)


def compute_source_coverage(sources):
    """Score whether non-empty sources were retrieved."""
    if not sources:
        return 0.0
    valid_sources = [
        s for s in sources
        if (isinstance(s, dict) and (s.get("text") or s.get("source") or s.get("url")))
        or (not isinstance(s, dict) and bool(str(s).strip()))
    ]
    if not valid_sources:
        return 0.0
    return round(min(len(valid_sources) / 3.0, 1.0), 3)


def compute_overall_score(keyword, faithfulness, source_cov, length, refusal):
    return round(
        keyword * 0.30 +
        faithfulness * 0.25 +
        source_cov * 0.15 +
        length * 0.15 +
        refusal * 0.15,
        3
    )


def evaluate_system(system_name, ask_fn, questions):
    print("\n" + "=" * 64)
    print(f"Evaluating: {system_name}")
    print("=" * 64)

    results = []
    for q in questions:
        print(f"\n  [{q['id']}] ({q['category']}) {q['question'][:55]}...")

        start = time.time()
        error_msg = None
        try:
            raw = ask_fn(q["question"])
            answer, sources = _normalize_output(raw)
        except Exception as e:
            error_msg = str(e)
            print(f"  ERROR: {error_msg}")
            answer, sources = "", []

        elapsed = round(time.time() - start, 2)

        keyword = compute_keyword_score(answer, q["expected_keywords"])
        faithfulness = compute_faithfulness(answer, sources)
        source_cov = compute_source_coverage(sources)
        length = compute_length_score(answer)
        refusal = compute_refusal_score(answer, q["category"])
        overall = compute_overall_score(keyword, faithfulness, source_cov, length, refusal)

        source_names = []
        for s in sources[:5]:
            if isinstance(s, dict):
                label = s.get("source") or s.get("filename") or s.get("url") or "chunk"
                source_names.append(str(label))

        print(f"  Time     : {elapsed}s | Sources: {len(sources)}")
        print(f"  Preview  : {answer[:85].replace(chr(10), ' ')}...")
        print(
            f"  Overall  : {overall} | KW: {keyword} | Faith: {faithfulness} | "
            f"Src: {source_cov} | Len: {length} | RefScore: {refusal}"
        )

        results.append({
            "question_id": q["id"],
            "question": q["question"],
            "category": q["category"],
            "system": system_name,
            "error": error_msg,
            "answer": answer[:600],
            "num_sources": len(sources),
            "top_sources": source_names,
            "response_time": elapsed,
            "keyword_score": keyword,
            "faithfulness": faithfulness,
            "source_coverage": source_cov,
            "length_score": length,
            "refusal_score": refusal,
            "overall_score": overall,
        })

    return results


def summarise(results, system_name):
    rows = [r for r in results if r["system"] == system_name]
    if not rows:
        return {"system": system_name}

    def avg(key):
        return round(statistics.mean(r[key] for r in rows), 3)

    times = [r["response_time"] for r in rows]
    return {
        "system": system_name,
        "avg_overall": avg("overall_score"),
        "avg_faithfulness": avg("faithfulness"),
        "avg_keyword": avg("keyword_score"),
        "avg_source_coverage": avg("source_coverage"),
        "avg_length": avg("length_score"),
        "avg_refusal": avg("refusal_score"),
        "avg_response_time": avg("response_time"),
        "median_response_time": round(statistics.median(times), 2),
        "max_response_time": round(max(times), 2),
        "errors": sum(1 for r in rows if r.get("error")),
        "total_questions": len(rows),
    }


def summarise_by_category(results):
    categories = sorted({r["category"] for r in results})
    systems = ["RAG System (Semantic + Web)", "BM25 Keyword Baseline", "Closed-Book Baseline"]
    breakdown = {}

    for cat in categories:
        breakdown[cat] = {}
        for sys_name in systems:
            subset = [r for r in results if r["category"] == cat and r["system"] == sys_name]
            if subset:
                breakdown[cat][sys_name] = {
                    "avg_overall": round(statistics.mean(r["overall_score"] for r in subset), 3),
                    "avg_keyword": round(statistics.mean(r["keyword_score"] for r in subset), 3),
                    "avg_faithfulness": round(statistics.mean(r["faithfulness"] for r in subset), 3),
                    "count": len(subset),
                }
    return breakdown


def print_table(summaries, category_breakdown):
    smap = {s["system"]: s for s in summaries}
    rag = smap.get("RAG System (Semantic + Web)", {})
    bm25 = smap.get("BM25 Keyword Baseline", {})
    cb = smap.get("Closed-Book Baseline", {})

    print("\n\n" + "=" * 76)
    print("EVALUATION RESULTS — SYSTEM COMPARISON TABLE")
    print("=" * 76)
    print(f"{'Metric':<26} {'RAG System':>14} {'BM25 Baseline':>15} {'Closed-Book':>14}")
    print("-" * 76)

    rows = [
        ("Overall Score", "avg_overall"),
        ("Keyword Relevance", "avg_keyword"),
        ("Faithfulness", "avg_faithfulness"),
        ("Source Coverage", "avg_source_coverage"),
        ("Answer Completeness", "avg_length"),
        ("Refusal/Abstain Score", "avg_refusal"),
        ("Avg Response Time (s)", "avg_response_time"),
        ("Median Time (s)", "median_response_time"),
        ("Max Time (s)", "max_response_time"),
    ]
    for label, key in rows:
        rv = rag.get(key, 0.0)
        bv = bm25.get(key, 0.0)
        cv = cb.get(key, 0.0)
        print(f"{label:<26} {rv:>14.3f} {bv:>15.3f} {cv:>14.3f}")

    print("=" * 76)
    print("\nBreakdown by Category (Average Overall & Faithfulness):")
    for cat, sys_scores in category_breakdown.items():
        r_ov = sys_scores.get("RAG System (Semantic + Web)", {}).get("avg_overall", 0.0)
        r_fa = sys_scores.get("RAG System (Semantic + Web)", {}).get("avg_faithfulness", 0.0)
        b_ov = sys_scores.get("BM25 Keyword Baseline", {}).get("avg_overall", 0.0)
        c_ov = sys_scores.get("Closed-Book Baseline", {}).get("avg_overall", 0.0)
        print(
            f"  {cat:<26} RAG: {r_ov:.3f} (Faith: {r_fa:.3f}) | "
            f"BM25: {b_ov:.3f} | Closed-Book: {c_ov:.3f}"
        )

    print(f"\nDate: {datetime.now().strftime('%d %B %Y, %I:%M %p')}")
    print(f"Questions: {rag.get('total_questions', 0)}")
    print("Model: qwen/qwen3.8-27b (Groq API)")
    print("Embedding: sentence-transformers/all-MiniLM-L6-v2")


def main():
    print("\n" + "=" * 64)
    print("RAG SYSTEM EVALUATION (20-QUESTION SUITE)")
    print(f"Started: {datetime.now().strftime('%d %B %Y, %I:%M %p')}")
    print("=" * 64)

    all_results = []

    all_results.extend(evaluate_system(
        "RAG System (Semantic + Web)",
        lambda q: ask(q, use_web=True),
        TEST_QUESTIONS
    ))
    all_results.extend(evaluate_system(
        "BM25 Keyword Baseline",
        ask_bm25,
        TEST_QUESTIONS
    ))
    all_results.extend(evaluate_system(
        "Closed-Book Baseline",
        ask_closedbook,
        TEST_QUESTIONS
    ))

    summaries = [
        summarise(all_results, "RAG System (Semantic + Web)"),
        summarise(all_results, "BM25 Keyword Baseline"),
        summarise(all_results, "Closed-Book Baseline"),
    ]
    category_breakdown = summarise_by_category(all_results)

    print_table(summaries, category_breakdown)

    output = {
        "evaluation_date": datetime.now().isoformat(),
        "num_questions": len(TEST_QUESTIONS),
        "summaries": summaries,
        "category_breakdown": category_breakdown,
        "detailed_results": all_results,
    }
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\nResults saved to: evaluation_results.json")


if __name__ == "__main__":
    main()