# Research and Package Notes

Last researched: 2026-07-17

These are source-backed observations followed by project inferences. They are not accepted
architecture decisions.

## Mixture-of-experts strategy

- [MixLoRA](https://arxiv.org/abs/2404.15159) inserts multiple LoRA experts into a frozen model with
  top-k routing and a load-balancing objective. This supports an adapter-MoE phase that is much more
  attainable than pretraining a sparse LLM from scratch.
- [Hugging Face PEFT adapter guidance](https://huggingface.co/docs/peft/conceptual_guides/adapter)
  documents multiple adapters and X-LoRA-style dynamic mixing. The exact implementation and runtime
  support must be spiked against the selected base model.
- [Yuan 2.0-M32](https://arxiv.org/abs/2405.17976) uses an attention-based expert router, showing that
  router design is itself a modeling surface rather than only a softmax plumbing detail.
- [Mixture-of-Depths](https://arxiv.org/abs/2404.02258) routes token positions through bounded compute.
  It is relevant to budgeted evidence/event processing but does not by itself provide domain experts.
- [LLM-based routing for trading](https://arxiv.org/abs/2501.09636) is very close to the proposed
  problem setting: an LLM routes among trading experts using price and news context. This means the
  project's differentiation cannot merely be "an LLM selects stock experts."

Project inference: begin with explicit experts/tools and a measurable router, then train specialist
adapters. Make point-in-time provenance, failure-aware routing, attention, and end-to-end evaluation
the differentiating research surface.

## Tool use and orchestration

- [Toolformer](https://arxiv.org/abs/2302.04761) frames tool use as learning when to call an API, its
  arguments, and how to incorporate results. It motivates later distillation, but stable typed tools
  and quality traces must come first.
- [Pydantic AI](https://pydantic.dev/docs/ai/overview/) currently provides typed agents, validated
  tools/outputs, model-provider abstraction, MCP/UI integrations, graph workflows, evals, tracing,
  human approval, and durable execution. These match the repository's Python/FastAPI shape.
- [Pydantic Settings](https://pydantic.dev/docs/validation/latest/concepts/pydantic_settings/) is the
  natural replacement for manual YAML/environment settings validation at process boundaries.
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) provides a smaller OpenAI-first
  set of agents, tools, handoffs, guardrails, sessions, human approval, and tracing. It is a strong
  alternative if provider neutrality becomes unimportant.
- [OpenAI Agents tracing](https://openai.github.io/openai-agents-python/tracing/) records generations,
  tools, handoffs, guardrails, and custom spans, illustrating the observability needed for the web
  explorer regardless of chosen orchestration library.

Project inference: use one orchestration framework, not several. Recommend Pydantic AI for the first
spike because Pydantic contracts/evals are central and the runtime should support local and hosted
models. Retain a thin internal port so the choice remains reversible.

## Attention and temporal graph prior art

- [GATv2](https://arxiv.org/abs/2105.14491) addresses the static attention limitation of original
  GAT and is already used in the repository.
- [Temporal Graph Networks](https://arxiv.org/abs/2006.10637) model dynamic graphs as timed events
  with memory and temporal embeddings; any temporal-graph novelty argument must compare against this
  family.
- A 2025 [Differential Graph Transformer for stock forecasting](https://arxiv.org/abs/2506.18717)
  uses changing stock relations and causal temporal attention. Dynamic relationship modeling alone
  is therefore not a sufficient novelty claim.
- PyTorch Geometric's current
  [GNN operator guide](https://pytorch-geometric.readthedocs.io/en/latest/notes/cheatsheet.html)
  provides GATv2, transformer, heterogeneous, relation-aware, and temporal building blocks that can
  support baselines before writing custom kernels.

Project inference: the PRTGA hypothesis should combine causal time, signed dynamic relationships,
source provenance/freshness, regime conditioning, and expert routing in a fully ablatable design.
The contribution must be established empirically and through a broader literature review.

## Financial LLM/agent evidence

- [FinGPT](https://arxiv.org/abs/2306.06031) emphasizes data curation and lightweight LoRA adaptation
  for open financial language models. The project's data manifests and provenance are core model
  infrastructure, not secondary ETL.
- [StockBench](https://arxiv.org/abs/2510.02209) reports that many capable LLM agents struggle to beat
  a simple buy-and-hold baseline in realistic sequential markets. Static finance QA and polished
  rationales are not sufficient evaluation.
- [MIRAI](https://arxiv.org/abs/2407.01231) evaluates tool-using agents on temporally structured event
  forecasting and highlights tool syntax, temporal reasoning, and incomplete evidence as distinct
  failure modes.

Project inference: maintain a research/decision-support boundary, benchmark simple baselines,
evaluate tool and temporal correctness separately, and require walk-forward testing with costs and
drawdown rather than optimizing headline accuracy.

## Package shortlist and cautions

| Concern | Candidate | Why it fits | Caution/gate |
| --- | --- | --- | --- |
| Contracts/settings | Pydantic v2, pydantic-settings | Typed JSON Schema boundaries shared by FastAPI and tools | Do not wrap hot tensor paths in BaseModel |
| Agents/evals | Pydantic AI/Evals/Graph | Provider-neutral typed tools, output validation, eval data | Choose after a vertical-slice spike |
| HTTP reliability | httpx, tenacity | Async pooling plus explicit bounded retries | Centralize policies; do not retry unsafe calls blindly |
| Local analytics | DuckDB, PyArrow, Polars optional | Point-in-time Parquet access and reproducible datasets | Pandas interop and dataset size should justify Polars |
| Model training | transformers, peft, trl, accelerate, safetensors | Established SLM/adapter training stack | Pin compatible versions after model selection |
| Graph modeling | torch-geometric | Existing dependency and strong baselines | Custom mechanism still needs clear tensor tests |
| CUDA serving | vLLM, bitsandbytes, flash-attn optional | Efficient server/quantization paths | Separate optional group; hardware/platform constraints |
| Apple/local serving | MLX or llama.cpp binding optional | Practical local SLM exploration on Apple hardware | Select one only after hardware/model decision |
| Tracking | MLflow + OpenTelemetry | Preserve model history; add cross-layer traces | Define redaction and sensitive-data policy |
| App | FastAPI + Streamlit first | Reuses current slice and accelerates trace discovery | Rich interactive graph/timeline UX may later need React |
| Quality | uv, Ruff, mypy, pytest, Hypothesis | Locked setup and boundary/property tests | Establish supported Python version first |

Avoid adding LangChain, LlamaIndex, a workflow engine, a vector database, and multiple serving
engines "just in case." Add them only when an approved use case is not met by the smaller stack.

## Codex workspace sources

OpenAI's official Codex manual was fetched and inspected on 2026-07-17. Relevant published pages:

- [AGENTS.md guidance](https://learn.chatgpt.com/docs/agent-configuration/agents-md)
- [Customization overview](https://learn.chatgpt.com/docs/customization/overview)
- [Build skills](https://learn.chatgpt.com/docs/build-skills)

The manual's practical guidance used here is to keep repo-level `AGENTS.md` concise, store detailed
task knowledge in linked docs, and place shared repository skills under `.agents/skills`.
