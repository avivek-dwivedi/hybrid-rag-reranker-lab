"""
Synthetic data generator for RAG system.
Generates realistic documents about AI engineering topics.
"""

import json
import random
from datetime import datetime, timedelta
from typing import Dict, List, Any
from pathlib import Path

from src.config import Config
from src.utils import save_jsonl


class SyntheticDataGenerator:
    """Generate synthetic documents and test queries for RAG evaluation."""
    
    def __init__(self):
        self.categories = [
            "RAG",
            "LLMOps",
            "MLOps",
            "AI Agents",
            "Computer Vision",
            "Model Serving",
            "Retrieval Benchmark",
            "Course FAQ",
            "Troubleshooting"
        ]
        
        # Document templates by category
        self.templates = {
            "RAG": [
                {
                    "title": "Understanding {topic} in Retrieval-Augmented Generation",
                    "keywords": ["retrieval", "embedding", "vector search", "semantic search"],
                    "content": "Retrieval-Augmented Generation (RAG) combines the power of large language models with external knowledge retrieval. {topic} is a crucial component that {explanation}. In production RAG systems, this approach helps {benefit}. Best practices include {practice1} and {practice2}. Common challenges involve {challenge}, which can be addressed by {solution}."
                },
                {
                    "title": "{topic} Strategies for Production RAG Systems",
                    "keywords": ["production", "optimization", "architecture"],
                    "content": "When deploying {topic} in production RAG environments, several key considerations emerge. {explanation} becomes critical for maintaining system performance. Teams should implement {practice1} to ensure {benefit}. Additionally, {practice2} helps mitigate {challenge}. Monitoring {solution} provides insights into system behavior."
                },
                {
                    "title": "Optimizing {topic} for Better Retrieval Quality",
                    "keywords": ["optimization", "quality", "performance"],
                    "content": "Retrieval quality directly impacts RAG system effectiveness. {topic} optimization involves {explanation}. Key metrics to track include {practice1} and {practice2}. Common issues like {challenge} can be resolved through {solution}. This leads to {benefit} in production deployments."
                }
            ],
            "LLMOps": [
                {
                    "title": "Implementing {topic} in LLM Operations",
                    "keywords": ["deployment", "monitoring", "observability"],
                    "content": "LLMOps encompasses the operational practices for deploying and managing large language models. {topic} plays a vital role in {explanation}. Organizations should focus on {practice1} and {practice2} to achieve {benefit}. Tools like Langfuse, LangSmith, and Weights & Biases help track {solution} while preventing {challenge}."
                },
                {
                    "title": "{topic} Best Practices for LLM Deployment",
                    "keywords": ["best practices", "deployment", "production"],
                    "content": "Successful LLM deployment requires careful attention to {topic}. {explanation} ensures system reliability and performance. Implementing {practice1} helps teams {benefit}. Combined with {practice2}, organizations can overcome {challenge} through {solution}. Monitoring and observability are essential components."
                },
                {
                    "title": "Advanced {topic} Techniques in LLMOps",
                    "keywords": ["advanced", "techniques", "optimization"],
                    "content": "Modern LLMOps practices incorporate advanced {topic} strategies. {explanation} provides significant advantages in production environments. Key implementations include {practice1} for {benefit} and {practice2} for handling {challenge}. The {solution} approach has proven effective across various use cases."
                }
            ],
            "MLOps": [
                {
                    "title": "{topic} in Machine Learning Operations",
                    "keywords": ["mlops", "automation", "pipeline"],
                    "content": "MLOps practices streamline the machine learning lifecycle. {topic} specifically addresses {explanation} in production systems. Teams implementing {practice1} see improvements in {benefit}. Combining this with {practice2} helps resolve {challenge} through {solution}. Continuous integration and deployment are key enablers."
                },
                {
                    "title": "Building Robust {topic} Pipelines",
                    "keywords": ["pipeline", "automation", "reliability"],
                    "content": "Production ML pipelines require robust {topic} implementation. {explanation} becomes critical for maintaining model quality. Best practices include {practice1} and {practice2}, which deliver {benefit}. Common pitfalls like {challenge} are addressed by {solution}, ensuring system reliability."
                }
            ],
            "AI Agents": [
                {
                    "title": "{topic} in Agentic AI Systems",
                    "keywords": ["agents", "autonomous", "tool use"],
                    "content": "AI agents represent a paradigm shift in artificial intelligence applications. {topic} enables agents to {explanation}. Effective agent design incorporates {practice1} and {practice2} to achieve {benefit}. Challenges such as {challenge} require careful handling through {solution}. Tools like LangChain and LlamaIndex facilitate agent development."
                },
                {
                    "title": "Designing {topic} for Multi-Agent Systems",
                    "keywords": ["multi-agent", "coordination", "collaboration"],
                    "content": "Multi-agent systems leverage {topic} for complex task coordination. {explanation} allows agents to work collaboratively. Implementing {practice1} ensures {benefit}, while {practice2} addresses {challenge} through {solution}. Agent orchestration and communication protocols are fundamental components."
                }
            ],
            "Computer Vision": [
                {
                    "title": "{topic} for Industrial Defect Detection",
                    "keywords": ["computer vision", "defect detection", "quality control"],
                    "content": "Computer vision revolutionizes industrial quality control through {topic}. {explanation} enables automated defect detection with high accuracy. Systems employ {practice1} and {practice2} to deliver {benefit}. Typical challenges include {challenge}, overcome by {solution}. Deep learning models like YOLO, Faster R-CNN, and EfficientDet are commonly deployed."
                },
                {
                    "title": "Implementing {topic} in Vision Inspection Systems",
                    "keywords": ["inspection", "automation", "quality assurance"],
                    "content": "Automated vision inspection systems rely on {topic} for reliable operation. {explanation} provides the foundation for accurate detection. Best practices involve {practice1} for {benefit} and {practice2} to mitigate {challenge}. The {solution} approach ensures consistent quality control in manufacturing environments."
                }
            ],
            "Model Serving": [
                {
                    "title": "{topic} in Production Model Serving",
                    "keywords": ["serving", "deployment", "inference"],
                    "content": "Efficient model serving is critical for AI application performance. {topic} addresses {explanation} in production environments. Using frameworks like vLLM, TGI (Text Generation Inference), and TensorRT optimizes {practice1} and {practice2}, resulting in {benefit}. Challenges such as {challenge} are handled through {solution}."
                },
                {
                    "title": "Optimizing {topic} for High-Throughput Inference",
                    "keywords": ["optimization", "throughput", "latency"],
                    "content": "High-throughput model serving requires careful {topic} optimization. {explanation} enables efficient resource utilization. Techniques like {practice1} and {practice2} dramatically improve {benefit}. Common bottlenecks including {challenge} are resolved through {solution}. Batching, caching, and quantization are key optimization strategies."
                }
            ],
            "Retrieval Benchmark": [
                {
                    "title": "Dense Retrieval for {topic}",
                    "keywords": ["dense retrieval", "semantic search", "paraphrase matching"],
                    "content": "Dense retrieval is strongest when the user's wording differs from the document wording but the meaning is the same. {topic} {explanation}. This helps {benefit} for paraphrased questions, semantic intent, and related concepts. However, dense-only retrieval can miss exact keywords, acronyms, or product names. Teams improve it by using {practice1} and {practice2}, while watching for {challenge} and addressing it through {solution}."
                },
                {
                    "title": "BM25 Retrieval for {topic}",
                    "keywords": ["bm25", "keyword matching", "exact recall"],
                    "content": "BM25 excels when the query contains exact words, identifiers, or acronyms that must be matched precisely. {topic} {explanation}. This helps {benefit} for keyword-heavy searches, logs, error messages, and named entities. The downside is weaker semantic understanding, so teams often combine it with {practice1} and {practice2} to overcome {challenge} via {solution}."
                },
                {
                    "title": "Hybrid Search and {topic}",
                    "keywords": ["hybrid search", "fusion", "reranking"],
                    "content": "Hybrid retrieval combines dense semantic matching with BM25 exact keyword recall, then uses a second stage to reorder the strongest candidates. {topic} {explanation}. This approach helps {benefit} because dense and sparse signals complement each other. In production, teams tune {practice1} and {practice2}, monitor {challenge}, and apply {solution} to keep rankings stable and useful."
                }
            ],
            "Course FAQ": [
                {
                    "title": "{topic} - Frequently Asked Questions",
                    "keywords": ["faq", "course", "learning"],
                    "content": "Students often ask about {topic} in AI engineering courses. {explanation} is the fundamental concept to understand. We recommend {practice1} and {practice2} to gain {benefit}. If you encounter {challenge}, try {solution}. Additional resources include documentation, tutorials, and community forums."
                },
                {
                    "title": "Getting Started with {topic}",
                    "keywords": ["getting started", "tutorial", "beginner"],
                    "content": "New learners approaching {topic} should understand that {explanation}. Start by implementing {practice1}, then progress to {practice2} for {benefit}. Avoid common mistakes like {challenge} by following {solution}. Hands-on practice accelerates learning significantly."
                }
            ],
            "Troubleshooting": [
                {
                    "title": "Troubleshooting {topic} Issues",
                    "keywords": ["troubleshooting", "debugging", "errors"],
                    "content": "Common {topic} issues often stem from {explanation}. First, verify {practice1} is correctly configured. Then check {practice2} for potential problems. Error messages related to {challenge} typically indicate {solution}. Systematic debugging and logging help identify root causes quickly."
                },
                {
                    "title": "Resolving {topic} Performance Problems",
                    "keywords": ["performance", "optimization", "debugging"],
                    "content": "Performance issues with {topic} frequently relate to {explanation}. Profiling reveals that {practice1} and {practice2} impact {benefit}. Address bottlenecks like {challenge} through {solution}. Monitoring tools and metrics provide valuable insights for optimization."
                }
            ]
        }
        
        # Topic-specific content generators
        self.topic_content = {
            "RAG": {
                "topics": [
                    "Hybrid Search", "Dense Retrieval", "Sparse Retrieval", "BM25 Algorithm",
                    "Embedding Models", "Vector Databases", "Semantic Search", "Chunk Optimization",
                    "Reranking", "Cross-Encoders", "Bi-Encoders", "Context Window Management",
                    "Retrieval Metrics", "RAG Evaluation", "Query Understanding", "Document Preprocessing"
                ],
                "explanations": [
                    "combines multiple retrieval strategies for better coverage",
                    "enables semantic understanding through vector representations",
                    "provides exact keyword matching capabilities",
                    "optimizes document relevance scoring",
                    "transforms text into meaningful numerical representations"
                ],
                "benefits": [
                    "improve answer accuracy and relevance",
                    "reduce hallucination in generated responses",
                    "handle diverse query types effectively",
                    "scale to large document collections"
                ],
                "practices": [
                    "chunk size optimization (500-800 characters)",
                    "overlap management for context continuity",
                    "metadata enrichment for better filtering",
                    "query expansion techniques",
                    "embedding model selection based on domain"
                ],
                "challenges": [
                    "balancing precision and recall",
                    "handling out-of-domain queries",
                    "managing embedding model costs",
                    "maintaining index freshness"
                ],
                "solutions": [
                    "implementing multi-stage retrieval pipelines",
                    "using hybrid search with configurable weights",
                    "caching frequently accessed embeddings",
                    "incremental index updates"
                ]
            },
            "LLMOps": {
                "topics": [
                    "Prompt Caching", "Response Monitoring", "Latency Optimization", "Cost Tracking",
                    "Model Versioning", "A/B Testing", "Fallback Strategies", "Rate Limiting",
                    "Observability", "Langfuse Integration", "Token Usage", "Error Handling",
                    "Retry Logic", "Circuit Breakers", "Load Balancing", "Model Routing"
                ],
                "explanations": [
                    "reduces latency by caching common prompt patterns",
                    "tracks model performance and quality metrics",
                    "minimizes response time through optimization",
                    "monitors API costs and usage patterns"
                ],
                "benefits": [
                    "reduce operational costs significantly",
                    "improve system reliability and uptime",
                    "enable data-driven decision making",
                    "maintain consistent user experience"
                ],
                "practices": [
                    "implementing comprehensive logging",
                    "setting up alerting for anomalies",
                    "establishing baseline performance metrics",
                    "conducting regular model evaluations"
                ],
                "challenges": [
                    "unpredictable API latencies",
                    "managing rate limits effectively",
                    "tracking complex conversation chains",
                    "attributing costs to features"
                ],
                "solutions": [
                    "using exponential backoff retry strategies",
                    "implementing fallback model cascades",
                    "deploying observability platforms like Langfuse",
                    "setting up cost monitoring dashboards"
                ]
            },
            "MLOps": {
                "topics": [
                    "Model Training Pipelines", "Feature Engineering", "Data Versioning", "Model Registry",
                    "Experiment Tracking", "Continuous Training", "Model Monitoring", "Drift Detection",
                    "A/B Testing", "Shadow Deployment", "Blue-Green Deployment", "Canary Releases",
                    "Pipeline Orchestration", "Resource Management", "Automated Retraining", "Model Governance"
                ],
                "explanations": [
                    "automates the model development lifecycle",
                    "ensures reproducibility and consistency",
                    "tracks model performance over time",
                    "manages model versions and deployments"
                ],
                "benefits": [
                    "faster model iteration and deployment",
                    "improved model quality and reliability",
                    "better collaboration across teams",
                    "reduced time to production"
                ],
                "practices": [
                    "version control for code, data, and models",
                    "automated testing and validation",
                    "containerization for consistency",
                    "infrastructure as code"
                ],
                "challenges": [
                    "model drift and degradation",
                    "managing training infrastructure",
                    "coordinating team workflows",
                    "ensuring model reproducibility"
                ],
                "solutions": [
                    "implementing continuous monitoring",
                    "using orchestration tools like Airflow or Kubeflow",
                    "establishing clear governance policies",
                    "automating retraining triggers"
                ]
            },
            "AI Agents": {
                "topics": [
                    "Tool Calling", "Function Execution", "Agent Planning", "Multi-Step Reasoning",
                    "Memory Management", "Agent Coordination", "Task Decomposition", "Autonomous Decision Making",
                    "ReAct Prompting", "Chain-of-Thought", "Tool Selection", "Error Recovery",
                    "Agent Evaluation", "Safety Guardrails", "Human-in-the-Loop", "Agent Orchestration"
                ],
                "explanations": [
                    "enables agents to interact with external systems",
                    "allows complex task decomposition and execution",
                    "provides memory for contextual understanding",
                    "coordinates multiple agents for complex workflows"
                ],
                "benefits": [
                    "automate complex multi-step workflows",
                    "reduce manual intervention requirements",
                    "handle dynamic and unpredictable scenarios",
                    "scale task complexity beyond single LLM calls"
                ],
                "practices": [
                    "clear tool descriptions and schemas",
                    "implementing safety checks and validation",
                    "providing structured output formats",
                    "establishing termination conditions"
                ],
                "challenges": [
                    "preventing infinite loops and recursion",
                    "managing agent decision quality",
                    "handling tool execution failures",
                    "maintaining context across steps"
                ],
                "solutions": [
                    "implementing step limits and timeouts",
                    "using structured prompting techniques like ReAct",
                    "providing comprehensive error handling",
                    "employing memory systems for context"
                ]
            },
            "Computer Vision": {
                "topics": [
                    "Object Detection", "Image Classification", "Defect Detection", "Semantic Segmentation",
                    "Instance Segmentation", "Anomaly Detection", "Quality Inspection", "Visual Defect Classification",
                    "Real-time Processing", "Model Optimization", "Edge Deployment", "Data Augmentation",
                    "Transfer Learning", "Few-Shot Learning", "Active Learning", "Synthetic Data Generation"
                ],
                "explanations": [
                    "identifies and localizes objects in images",
                    "classifies defects based on visual patterns",
                    "segments image regions for detailed analysis",
                    "detects anomalies in manufacturing processes"
                ],
                "benefits": [
                    "automate quality control processes",
                    "achieve consistent inspection accuracy",
                    "reduce manual labor costs",
                    "enable 24/7 production monitoring"
                ],
                "practices": [
                    "collecting diverse training datasets",
                    "implementing data augmentation strategies",
                    "using pre-trained models as starting points",
                    "optimizing models for inference speed"
                ],
                "challenges": [
                    "limited labeled data availability",
                    "handling lighting and environmental variations",
                    "achieving real-time inference speeds",
                    "detecting rare defect types"
                ],
                "solutions": [
                    "employing transfer learning from large datasets",
                    "using synthetic data generation techniques",
                    "implementing model quantization and pruning",
                    "applying active learning for data efficiency"
                ]
            },
            "Model Serving": {
                "topics": [
                    "vLLM Serving", "TGI (Text Generation Inference)", "Ollama Deployment", "TensorRT Optimization",
                    "Batching Strategies", "Dynamic Batching", "Quantization", "Model Compression",
                    "Load Balancing", "Horizontal Scaling", "GPU Utilization", "Memory Management",
                    "Request Routing", "Model Caching", "Warm-up Strategies", "Inference Optimization"
                ],
                "explanations": [
                    "maximizes GPU utilization for inference",
                    "reduces latency through intelligent batching",
                    "optimizes memory usage for large models",
                    "enables efficient model deployment"
                ],
                "benefits": [
                    "higher throughput and lower latency",
                    "reduced infrastructure costs",
                    "better resource utilization",
                    "improved user experience"
                ],
                "practices": [
                    "implementing continuous batching",
                    "using model quantization (INT8/FP16)",
                    "optimizing batch sizes for throughput",
                    "monitoring GPU metrics continuously"
                ],
                "challenges": [
                    "memory constraints with large models",
                    "balancing latency and throughput",
                    "handling variable request patterns",
                    "managing model loading times"
                ],
                "solutions": [
                    "using PagedAttention for memory efficiency",
                    "implementing request prioritization",
                    "deploying model replicas for high availability",
                    "applying tensor parallelism for large models"
                ]
            },
            "Retrieval Benchmark": {
                "topics": [
                    "Semantic Paraphrase Matching", "Exact Keyword Recall", "Hybrid Retrieval Fusion", "Cross-Encoder Reranking",
                    "Query Expansion", "Recall Improvement", "Precision Re-ranking", "Ranking Calibration"
                ],
                "explanations": [
                    "matches meaning even when the wording is different",
                    "captures exact terms, acronyms, and named entities",
                    "combines semantic and keyword signals for better coverage",
                    "reorders top candidates using pairwise relevance signals"
                ],
                "benefits": [
                    "improve recall on paraphrased questions",
                    "improve precision on exact-match questions",
                    "balance semantic understanding with keyword recall",
                    "surface the most relevant source among close candidates"
                ],
                "practices": [
                    "testing dense and BM25 side by side",
                    "using query expansion for ambiguous phrasing",
                    "tuning fusion weights for the domain",
                    "running a reranker on the top candidate pool"
                ],
                "challenges": [
                    "dense retrieval missing exact acronyms",
                    "BM25 missing paraphrased meaning",
                    "hybrid fusion producing tied scores",
                    "reranker latency on large candidate sets"
                ],
                "solutions": [
                    "using hybrid search as the default first stage",
                    "adding a reranker only after high-recall retrieval",
                    "monitoring rank shifts between stages",
                    "keeping candidate pools small and focused"
                ]
            },
            "Course FAQ": {
                "topics": [
                    "Environment Setup", "Dependency Installation", "API Configuration", "Project Structure",
                    "Debugging Tips", "Best Practices", "Assignment Submission", "Resource Access",
                    "Tool Installation", "Common Errors", "Getting Help", "Project Ideas",
                    "Learning Path", "Prerequisites", "Time Commitment", "Career Guidance"
                ],
                "explanations": [
                    "provides foundational knowledge for course success",
                    "clarifies common points of confusion",
                    "guides students through technical setup",
                    "establishes best practices early"
                ],
                "benefits": [
                    "faster onboarding and productivity",
                    "reduced frustration and errors",
                    "better learning outcomes",
                    "stronger foundation for advanced topics"
                ],
                "practices": [
                    "following setup instructions carefully",
                    "asking questions early and often",
                    "practicing hands-on exercises regularly",
                    "reviewing documentation thoroughly"
                ],
                "challenges": [
                    "environment configuration issues",
                    "understanding complex concepts",
                    "managing time effectively",
                    "staying motivated through difficulties"
                ],
                "solutions": [
                    "using provided templates and examples",
                    "joining study groups and discussions",
                    "breaking down complex topics into smaller parts",
                    "seeking help from instructors and peers"
                ]
            },
            "Troubleshooting": {
                "topics": [
                    "Connection Errors", "Import Failures", "Memory Issues", "Performance Bottlenecks",
                    "API Timeouts", "Authentication Problems", "Configuration Errors", "Version Conflicts",
                    "Resource Exhaustion", "Network Issues", "Data Loading Errors", "Model Loading Failures",
                    "Encoding Issues", "Permission Errors", "Path Problems", "Runtime Errors"
                ],
                "explanations": [
                    "typically caused by configuration mismatches",
                    "often related to environment setup problems",
                    "frequently stems from resource limitations",
                    "usually indicates missing dependencies or wrong versions"
                ],
                "benefits": [
                    "restore system functionality quickly",
                    "prevent similar issues in the future",
                    "improve system reliability",
                    "reduce downtime and frustration"
                ],
                "practices": [
                    "checking logs for error messages",
                    "verifying configuration settings",
                    "testing with minimal examples",
                    "isolating the root cause systematically"
                ],
                "challenges": [
                    "intermittent failures that are hard to reproduce",
                    "complex error messages that are unclear",
                    "multiple interacting problems",
                    "lack of detailed logging information"
                ],
                "solutions": [
                    "enabling verbose logging for diagnostics",
                    "using debugging tools and breakpoints",
                    "consulting documentation and community forums",
                    "testing components in isolation"
                ]
            }
        }
    
    def _get_random_content(self, category: str) -> Dict[str, Any]:
        """Get random content components for a category."""
        content = self.topic_content.get(category, self.topic_content["RAG"])
        
        return {
            "topic": random.choice(content["topics"]),
            "explanation": random.choice(content["explanations"]),
            "benefit": random.choice(content["benefits"]),
            "practice1": random.choice(content["practices"]),
            "practice2": random.choice([p for p in content["practices"]]),
            "challenge": random.choice(content["challenges"]),
            "solution": random.choice(content["solutions"])
        }
    
    def generate_document(self, doc_id: int, category: str) -> Dict[str, Any]:
        """Generate a single synthetic document."""
        template = random.choice(self.templates[category])
        content_vars = self._get_random_content(category)
        
        # Fill in template
        title = template["title"].format(**content_vars)
        content = template["content"].format(**content_vars)
        
        # Add some variation to content length
        if random.random() > 0.7:
            # Add an extra paragraph
            extra_content = f" In practice, successful implementation of {content_vars['topic']} requires careful consideration of {content_vars['practice1']}. This approach has been validated across numerous production deployments."
            content += extra_content
        
        # Generate creation date (last 6 months)
        days_ago = random.randint(0, 180)
        created_at = (datetime.now() - timedelta(days=days_ago)).isoformat()
        
        return {
            "doc_id": f"doc_{doc_id:04d}",
            "title": title,
            "category": category,
            "content": content,
            "metadata": {
                "keywords": template["keywords"],
                "topic": content_vars["topic"],
                "difficulty": random.choice(["beginner", "intermediate", "advanced"]),
                "estimated_read_time": f"{random.randint(3, 10)} min"
            },
            "source_type": "synthetic",
            "created_at": created_at
        }

    def build_curated_benchmark(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Hand-crafted documents + queries that force the retrieval stages to
        DISAGREE, so the UI can show a real role for each stage:

        - BM25-only wins: docs carry a unique literal token (error code, env
          flag, product codename) that dense embeddings blur but exact-match
          keyword search nails.
        - Dense-only wins: paraphrase docs that share meaning but almost no
          surface words with the query, so BM25 misses them.
        - Reranker wins: one genuinely relevant doc plus lexical decoys that
          share keywords but answer a different question, so the cross-encoder
          has to reorder near-tied first-stage candidates.
        """
        now = datetime.now()

        def _doc(doc_id, title, content, keywords, topic, role):
            return {
                "doc_id": doc_id,
                "title": title,
                "category": "Retrieval Benchmark",
                "content": content.strip(),
                "metadata": {
                    "keywords": keywords,
                    "topic": topic,
                    "difficulty": "advanced",
                    "estimated_read_time": "3 min",
                    "benchmark_role": role,
                },
                "source_type": "curated_benchmark",
                "created_at": now.isoformat(),
            }

        documents = [
            # --- BM25-only wins: unique literal tokens dense search blurs ---
            _doc(
                "bench_0001",
                "Resolving the ERR_RECALL_4096 Retrieval Fault",
                """
The ERR_RECALL_4096 fault is raised by the shard router whenever a single upsert batch exceeds 4096 vectors. The first place operators notice ERR_RECALL_4096 is the gateway log, usually right after a bulk import job. Because the code ERR_RECALL_4096 comes from the router and not the embedding worker, restarting the embedding worker will never clear ERR_RECALL_4096.

To clear ERR_RECALL_4096, drop the batch ceiling below 4096 vectors and replay the rejected upsert from the last committed offset. The runbook for ERR_RECALL_4096 lists exactly three checks: confirm the shard count, confirm the configured batch ceiling, and confirm the replay offset. Every ERR_RECALL_4096 event carries a router trace id, and that trace id is the only field that maps a single ERR_RECALL_4096 occurrence back to the offending batch.

A frequent mistake is to treat ERR_RECALL_4096 as an out-of-memory condition. It is not. ERR_RECALL_4096 is purely a batch-ceiling guard, so adding RAM or GPUs does nothing. Once the ceiling is corrected the ERR_RECALL_4096 fault stops immediately, with no hardware change required. Keep the ERR_RECALL_4096 entry near the top of the on-call runbook so a new engineer can resolve it within minutes instead of escalating.
""",
                ["ERR_RECALL_4096", "shard router", "batch ceiling", "runbook", "replay offset"],
                "ERR_RECALL_4096 fault",
                "bm25",
            ),
            _doc(
                "bench_0002",
                "Configuring the HYBRID_ALPHA_OVERRIDE Flag",
                """
HYBRID_ALPHA_OVERRIDE is the environment flag that pins the fusion weight between dense and keyword scores. By default the fusion layer auto-tunes the blend, but setting HYBRID_ALPHA_OVERRIDE forces a fixed alpha for every query. Operators reach for HYBRID_ALPHA_OVERRIDE when a benchmark needs a reproducible, frozen weighting.

To enable it, export HYBRID_ALPHA_OVERRIDE=0.6 before the service boots; the value is read once at startup, so changing HYBRID_ALPHA_OVERRIDE at runtime has no effect until a restart. A value of 0.6 means sixty percent dense and forty percent keyword. If HYBRID_ALPHA_OVERRIDE is unset, the auto-tuner resumes control. Setting HYBRID_ALPHA_OVERRIDE outside the range 0.0 to 1.0 is rejected at boot with a clear validation message.

The most common support question is why a tuning change had no impact: nine times out of ten HYBRID_ALPHA_OVERRIDE is still exported in the shell profile and is silently overriding the auto-tuner. Always grep the environment for HYBRID_ALPHA_OVERRIDE before reporting a fusion bug.
""",
                ["HYBRID_ALPHA_OVERRIDE", "fusion weight", "alpha", "environment flag", "auto-tuner"],
                "HYBRID_ALPHA_OVERRIDE flag",
                "bm25",
            ),
            _doc(
                "bench_0003",
                "What QdrantFusion RRF-60 Actually Does",
                """
QdrantFusion RRF-60 is the internal codename for the reciprocal-rank-fusion module shipped in the 60th sprint. QdrantFusion RRF-60 merges the dense candidate list and the keyword candidate list using a rank constant of 60, which is where the '60' in QdrantFusion RRF-60 comes from. Releases before QdrantFusion RRF-60 used a constant of 40 and produced noticeably noisier blends.

QdrantFusion RRF-60 exposes two counters: fusion_hits and fusion_misses. When QdrantFusion RRF-60 reports a rising fusion_misses rate, one candidate list is arriving empty, usually the keyword side. QdrantFusion RRF-60 does not embed or tokenize anything itself; it only fuses two ranked lists, so any recall problem in QdrantFusion RRF-60 traces back to an upstream retriever, never to the fusion math. Pin the QdrantFusion RRF-60 version in the lockfile so benchmark numbers stay comparable across sprints.
""",
                ["QdrantFusion RRF-60", "reciprocal rank fusion", "rank constant", "fusion_misses", "lockfile"],
                "QdrantFusion RRF-60 module",
                "bm25",
            ),
            # --- Dense-only wins: same meaning, almost no shared surface words ---
            _doc(
                "bench_0004",
                "Matching Answers When People Reword the Same Idea",
                """
Readers rarely phrase a question the way the source material was written. One author may write \"reduce latency under load\" while a reader types \"make it faster when lots of people use it at once.\" Those two sentences share almost no words, yet they express the same intent. Embedding-based retrieval captures that shared meaning by mapping both the question and the source into one vector space, where closeness reflects intent rather than spelling.

Because the comparison happens in meaning-space, a reworded or paraphrased question still lands near its true answer even when not a single keyword matches. Synonyms, abbreviations expanded into full phrases, and casual rephrasings all collapse toward the same region. This is why semantic neighbors are surfaced for questions that a literal word-for-word matcher would miss entirely.

The practical payoff is robustness to how people actually talk. Support tickets, voice transcripts, and chat messages seldom reuse the documentation's exact terms, and meaning-based matching is what lets the right answer rise to the top despite the mismatch in surface words.
""",
                ["meaning", "intent", "paraphrase", "semantic neighbors", "vector space"],
                "semantic matching of reworded questions",
                "dense",
            ),
            _doc(
                "bench_0005",
                "Equivalence by Meaning, Not by Shared Words",
                """
Two notes can describe an identical concept while sharing no vocabulary. \"Prevent the model from inventing facts\" and \"stop the assistant from making things up\" point at the same behavior, hallucination control, yet a keyword index treats them as unrelated. Meaning-aware matching recognizes the equivalence because both sentences map to nearby points once encoded.

This equivalence-by-meaning is what lets a reader find guidance written long ago in different terminology. A request about \"curbing confident but wrong answers\" will surface a passage titled \"reducing overconfident errors\" even though the wording diverges. The closer two texts sit in the encoded space, the more likely they answer one another, regardless of which exact terms each happens to use.

When the goal is to retrieve by intent, this tolerance for paraphrase is the whole point: it rewards what the text means over which letters it spells.
""",
                ["equivalence", "synonyms", "encoded space", "intent", "paraphrase tolerance"],
                "meaning-based equivalence",
                "dense",
            ),
            # --- Reranker wins: one true answer + lexical decoys to reorder ---
            _doc(
                "bench_0006",
                "Why a Cross-Encoder Reranker Reorders Near-Tied Candidates",
                """
A first-stage retriever ranks candidates cheaply, so it often promotes passages that merely overlap in vocabulary with the query. A cross-encoder reranker takes a second, more expensive pass: it reads the query and each candidate together and scores whether the candidate actually answers the query, not just whether they share tokens.

That joint reading is why the reranker can push down a passage that repeats the query's keywords while addressing a different question, and pull up a passage that answers the real intent even with fewer matching words. The reranker weighs word order, negation, and the relationship between question and candidate, signals the first-stage bag-of-words and single-vector scores cannot fully capture.

The payoff shows up exactly when several candidates look equally good to the first stage. The reranker breaks those near-ties by judging true relevance, reordering the shortlist so the passage that genuinely responds to the question ends up on top.
""",
                ["cross-encoder", "reranker", "second pass", "true relevance", "reorder"],
                "cross-encoder reranking reasoning",
                "reranker",
            ),
            _doc(
                "bench_0007",
                "Page Size and Scrolling Through Result Candidates",
                """
Every result page shows a fixed number of candidates, and a passage that scrolls past the page boundary is paginated onto the next screen. Tuning how many candidates fit on one page is an interface question, not a relevance question. Designers pick a page size so the list of candidates stays readable.

When a passage of results is long, pagination keeps the keywords of the navigation controls, next, previous, first, last, consistent across screens. None of this changes the ranking of candidates; it only changes how many candidates a reader sees per page. The question of page size is about layout and scrolling comfort, and the passage shown first is simply whatever the upstream ranker already decided.
""",
                ["page size", "pagination", "candidates", "navigation", "scrolling"],
                "result pagination layout",
                "reranker_decoy",
            ),
            _doc(
                "bench_0008",
                "Reordering Photo Candidates by Visual Similarity",
                """
In a photo library, a second pass can reorder candidate images by visual similarity after an initial keyword filter on the captions. The captions share words with the user's question, yet the actual reordering is driven by pixels, not by reading the question and a passage together. This image reranker never inspects sentence meaning; it compares color and shape histograms between candidate thumbnails.

Because it works on pictures, this kind of reranking says nothing about why a text passage that only shares keywords would be demoted. The vocabulary overlaps, candidate, rerank, score, but the mechanism and the domain are completely different.
""",
                ["image reranking", "visual similarity", "thumbnails", "candidate", "histogram"],
                "image reranking by pixels",
                "reranker_decoy",
            ),
        ]

        queries = [
            {
                "query_id": "bench_query_0001",
                "query": "What fixes the ERR_RECALL_4096 fault?",
                "relevant_doc_ids": ["bench_0001"],
                "category": "Retrieval Benchmark",
                "difficulty": "hard",
                "expected_best_stage": "bm25",
                "stage_hint": "Exact error code only keyword search matches reliably; dense blurs the literal token.",
            },
            {
                "query_id": "bench_query_0002",
                "query": "How do I enable the HYBRID_ALPHA_OVERRIDE flag?",
                "relevant_doc_ids": ["bench_0002"],
                "category": "Retrieval Benchmark",
                "difficulty": "hard",
                "expected_best_stage": "bm25",
                "stage_hint": "Exact config-flag name is a literal token BM25 nails and dense underweights.",
            },
            {
                "query_id": "bench_query_0003",
                "query": "What does QdrantFusion RRF-60 do?",
                "relevant_doc_ids": ["bench_0003"],
                "category": "Retrieval Benchmark",
                "difficulty": "hard",
                "expected_best_stage": "bm25",
                "stage_hint": "Unique product codename; exact keyword match beats semantic similarity.",
            },
            {
                "query_id": "bench_query_0004",
                "query": "If someone asks for the same idea using completely different vocabulary, how does the engine still find the matching answer?",
                "relevant_doc_ids": ["bench_0004", "bench_0005"],
                "category": "Retrieval Benchmark",
                "difficulty": "hard",
                "expected_best_stage": "dense",
                "stage_hint": "Paraphrased intent with little word overlap; dense meaning-space wins, BM25 misses.",
            },
            {
                "query_id": "bench_query_0005",
                "query": "Why does the second-pass model demote a passage that only shares keywords but answers a different question?",
                "relevant_doc_ids": ["bench_0006"],
                "category": "Retrieval Benchmark",
                "difficulty": "hard",
                "expected_best_stage": "reranker",
                "stage_hint": "Decoys share vocabulary; only the cross-encoder reorders near-tied candidates by true relevance.",
            },
        ]

        return {"documents": documents, "queries": queries}

    def generate_documents(self, num_docs: int = 250) -> List[Dict[str, Any]]:
        """
        Generate synthetic documents distributed across categories.
        
        Args:
            num_docs: Number of documents to generate
            
        Returns:
            List of document dictionaries
        """
        documents = []
        
        # Distribute documents across categories
        # Some categories get more documents
        category_weights = {
            "RAG": 0.22,
            "LLMOps": 0.16,
            "MLOps": 0.13,
            "AI Agents": 0.13,
            "Computer Vision": 0.10,
            "Model Serving": 0.08,
            "Retrieval Benchmark": 0.10,
            "Course FAQ": 0.04,
            "Troubleshooting": 0.04
        }
        
        category_counts = {
            cat: int(num_docs * weight) 
            for cat, weight in category_weights.items()
        }
        
        # Ensure we generate exactly num_docs
        total = sum(category_counts.values())
        if total < num_docs:
            category_counts["RAG"] += (num_docs - total)
        
        doc_id = 1
        for category, count in category_counts.items():
            for _ in range(count):
                doc = self.generate_document(doc_id, category)
                documents.append(doc)
                doc_id += 1

        # Inject curated benchmark docs that force the stages to disagree
        documents.extend(self.build_curated_benchmark()["documents"])

        # Shuffle to mix categories
        random.shuffle(documents)
        
        return documents
    
    def generate_test_queries(self, documents: List[Dict[str, Any]], num_queries: int = 50) -> List[Dict[str, Any]]:
        """
        Generate test queries with ground truth relevant doc_ids.
        
        Args:
            documents: List of generated documents
            num_queries: Number of test queries to generate
            
        Returns:
            List of query dictionaries with ground truth
        """
        queries = []
        
        # Query templates
        query_templates = [
            "What is {topic}?",
            "How does {topic} work?",
            "Explain {topic} in simple terms",
            "Why do we need {topic}?",
            "What are the benefits of {topic}?",
            "How to implement {topic}?",
            "What are common challenges with {topic}?",
            "How to troubleshoot {topic}?",
            "What are best practices for {topic}?",
            "Difference between {topic1} and {topic2}?",
            "How to optimize {topic}?",
            "What tools are used for {topic}?",
            "How does {topic} improve {aspect}?",
            "When should I use {topic}?",
            "What are alternatives to {topic}?"
        ]

        benchmark_query_templates = {
            "dense": [
                "When is dense retrieval better than BM25 for paraphrased questions?",
                "Why does semantic search handle reworded queries better?",
                "How does dense retrieval help when the query uses different wording?"
            ],
            "bm25": [
                "When is BM25 better for exact keywords, acronyms, and names?",
                "Why does keyword search work well for exact match queries?",
                "How does BM25 help when the query contains a product name or error code?"
            ],
            "hybrid": [
                "Why does hybrid search outperform dense-only retrieval?",
                "How does combining BM25 and dense search improve retrieval quality?",
                "When should I use hybrid search instead of a single retriever?"
            ]
        }
        
        # Build doc index by topic and category
        docs_by_topic = {}
        docs_by_category = {}
        
        for doc in documents:
            topic = doc["metadata"]["topic"]
            category = doc["category"]
            
            if topic not in docs_by_topic:
                docs_by_topic[topic] = []
            docs_by_topic[topic].append(doc["doc_id"])
            
            if category not in docs_by_category:
                docs_by_category[category] = []
            docs_by_category[category].append(doc["doc_id"])
        
        for i in range(num_queries):
            # Pick a random topic
            topic = random.choice(list(docs_by_topic.keys()))
            relevant_docs = docs_by_topic[topic]

            topic_docs = [doc for doc in documents if doc["metadata"]["topic"] == topic]
            topic_category = topic_docs[0]["category"] if topic_docs else None
            
            # Pick query template
            if topic_category == "Retrieval Benchmark":
                topic_lower = topic.lower()
                if "dense" in topic_lower or "semantic" in topic_lower:
                    template = random.choice(benchmark_query_templates["dense"])
                elif "bm25" in topic_lower or "keyword" in topic_lower or "exact" in topic_lower:
                    template = random.choice(benchmark_query_templates["bm25"])
                elif "hybrid" in topic_lower:
                    template = random.choice(benchmark_query_templates["hybrid"])
                else:
                    template = random.choice(query_templates)
            else:
                template = random.choice(query_templates)
            
            # Handle templates with multiple topics
            if "{topic1}" in template and "{topic2}" in template:
                topic2 = random.choice([t for t in docs_by_topic.keys() if t != topic])
                query_text = template.format(topic1=topic, topic2=topic2)
                # Ground truth includes docs from both topics
                relevant_docs = list(set(docs_by_topic[topic] + docs_by_topic.get(topic2, [])))
            elif "{aspect}" in template:
                aspects = ["performance", "reliability", "accuracy", "efficiency", "scalability"]
                query_text = template.format(topic=topic, aspect=random.choice(aspects))
            elif topic_category == "Retrieval Benchmark":
                query_text = template.format(topic=topic)
            else:
                query_text = template.format(topic=topic)

            expected_best_stage = None
            stage_hint = None
            if topic_category == "Retrieval Benchmark":
                if "dense" in query_text.lower() or "semantic" in query_text.lower():
                    expected_best_stage = "dense"
                    stage_hint = "Best when meaning matters more than exact wording."
                elif "bm25" in query_text.lower() or "keyword" in query_text.lower() or "exact" in query_text.lower():
                    expected_best_stage = "bm25"
                    stage_hint = "Best when the exact term must appear in the result."
                elif "hybrid" in query_text.lower():
                    expected_best_stage = "hybrid"
                    stage_hint = "Best when both semantic and keyword signals matter."
                elif "rerank" in query_text.lower() or "ranking" in query_text.lower():
                    expected_best_stage = "reranker"
                    stage_hint = "Best when a second pass should reorder close candidates."
            
            # Get category for metadata
            category = None
            for doc in documents:
                if doc["doc_id"] in relevant_docs:
                    category = doc["category"]
                    break
            
            queries.append({
                "query_id": f"query_{i+1:04d}",
                "query": query_text,
                "relevant_doc_ids": relevant_docs[:5],  # Top 5 most relevant
                "category": category,
                "difficulty": random.choice(["easy", "medium", "hard"]),
                "expected_best_stage": expected_best_stage,
                "stage_hint": stage_hint
            })

        # Append curated benchmark queries (only those whose ground-truth docs
        # are present), so the UI demos have guaranteed stage-diverging cases
        present_doc_ids = {doc["doc_id"] for doc in documents}
        for cq in self.build_curated_benchmark()["queries"]:
            if any(d in present_doc_ids for d in cq["relevant_doc_ids"]):
                queries.append(cq)
        
        return queries
    
    def generate_and_save(self, num_docs: int = 250, num_queries: int = 50) -> None:
        """
        Generate and save synthetic documents and test queries.
        
        Args:
            num_docs: Number of documents to generate
            num_queries: Number of test queries to generate
        """
        print(f"Generating {num_docs} synthetic documents...")
        documents = self.generate_documents(num_docs)
        
        print(f"Saving documents to {Config.SYNTHETIC_DOCS_FILE}...")
        save_jsonl(documents, Config.SYNTHETIC_DOCS_FILE)
        
        print(f"Generating {num_queries} test queries...")
        queries = self.generate_test_queries(documents, num_queries)
        
        print(f"Saving test queries to {Config.TEST_QUERIES_FILE}...")
        save_jsonl(queries, Config.TEST_QUERIES_FILE)
        
        # Print statistics
        print("\n" + "="*60)
        print("Data Generation Summary")
        print("="*60)
        print(f"Total Documents: {len(documents)}")
        print(f"Total Test Queries: {len(queries)}")
        print("\nDocuments by Category:")
        from collections import Counter
        category_counts = Counter(doc["category"] for doc in documents)
        for category, count in sorted(category_counts.items()):
            print(f"  {category}: {count}")
        print("\nQueries by Difficulty:")
        difficulty_counts = Counter(q["difficulty"] for q in queries)
        for difficulty, count in sorted(difficulty_counts.items()):
            print(f"  {difficulty}: {count}")
        print("="*60)
        print("✅ Data generation complete!")


if __name__ == "__main__":
    generator = SyntheticDataGenerator()
    generator.generate_and_save(num_docs=250, num_queries=50)
