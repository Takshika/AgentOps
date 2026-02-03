# Jenkins + LangChain CI/CD Assistant (Demo)

This is a small demo showing how to use **LangChain** (not LangGraph yet) to
analyze a **failed Jenkins pipeline** and suggest a remediation.

The idea is:

1. Fetch a Jenkins build log.
2. Use an LLM via LangChain to:
   - Summarize the failure.
   - Identify the failing stage.
   - Suggest a fix.
3. Return a structured JSON-like object you could feed into further automation
   (for example, a LangGraph-based self-healing system later).

## How it works

- `analyze_pipeline.py`:
  - Defines a Jenkins tool (`get_jenkins_log`) that fetches console logs.
  - Uses `ChatOpenAI` + a prompt template to analyze the log.
  - Uses `with_structured_output` to produce a validated `PipelineAnalysis` object.

This is intentionally simple and linear so it’s easy to explain in an interview:

> Before: Jenkins + scripts + humans reading logs.  
> After: Jenkins + LangChain + model that reads the log and proposes next steps.
