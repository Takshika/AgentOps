
---

## 4. analyze_pipeline.py

```python
# analyze_pipeline.py
import argparse
import json
import os
from typing import Optional

import requests
from pydantic import BaseModel, Field, ValidationError

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


# ---------- 1. Structured output model ----------

class PipelineAnalysis(BaseModel):
    summary: str = Field(..., description="Short summary of why the pipeline failed")
    failing_stage: str = Field(..., description="Name/description of the failing stage or step")
    severity: str = Field(..., description="low / medium / high")
    suggested_fix: str = Field(..., description="Concrete suggestion on what to change or try next")


# ---------- 2. Jenkins log helper (simple tool) ----------

def get_jenkins_log(build_url: str,
                    user: Optional[str] = None,
                    token: Optional[str] = None) -> str:
    """
    Fetch Jenkins console log for a specific build.

    This assumes Jenkins exposes logs at: <build_url>/consoleText
    and that user/token is a valid API user, if authentication is required.
    """
    console_url = build_url.rstrip("/") + "/consoleText"

    auth = (user, token) if user and token else None
    resp = requests.get(console_url, auth=auth, timeout=15)

    if resp.status_code != 200:
        raise RuntimeError(
            f"Failed to fetch Jenkins log from {console_url}: "
            f"{resp.status_code} {resp.text[:200]}"
        )

    return resp.text


# ---------- 3. LangChain LLM + prompt ----------

def build_analysis_chain() -> ChatOpenAI:
    """
    Create a LangChain LLM instance configured for structured output.
    We return the LLM with a structured_output wrapper; the prompt is separate.
    """
    model_name = os.environ.get("OPENAI_MODEL_NAME", "gpt-4.1-mini")
    llm = ChatOpenAI(model=model_name)
    return llm.with_structured_output(PipelineAnalysis)


PROMPT = ChatPromptTemplate.from_template("""
You are a senior DevOps / SRE engineer.

You are given the console log of a Jenkins pipeline build that FAILED.

Read the log and respond as a JSON object with fields:
- summary: short explanation of why it failed
- failing_stage: stage or step where it failed (best guess)
- severity: "low", "medium", or "high" (impact / urgency)
- suggested_fix: concrete action to fix or investigate next

Be practical and specific.

JENKINS LOG:
----------------
{log}
""")


def analyze_log_text(log_text: str) -> PipelineAnalysis:
    """
    Run the LangChain pipeline: prompt -> structured LLM output.
    """
    llm_structured = build_analysis_chain()
    chain = PROMPT | llm_structured
    return chain.invoke({"log": log_text})


# ---------- 4. Sample log for --sample mode ----------

SAMPLE_LOG = """
Started by upstream project "build-backend" build number 42
Building in workspace /var/lib/jenkins/workspace/deploy-api

[Stage] Checkout
 > git rev-parse --is-inside-work-tree # timeout=10
Fetching upstream changes from origin
...

[Stage] Build
[INFO] Scanning for projects...
[INFO] ------------------------------------------------------------------------
[INFO] BUILD FAILURE
[INFO] ------------------------------------------------------------------------
[ERROR] Failed to execute goal org.apache.maven.plugins:maven-surefire-plugin:2.22.0:test
[ERROR] There are test failures.

Please refer to /var/lib/jenkins/workspace/deploy-api/target/surefire-reports for the individual test results.
[ERROR] Failed to execute goal org.apache.maven.plugins:maven-surefire-plugin:2.22.0:test
[ERROR] Tests run: 42, Failures: 1, Errors: 0, Skipped: 0

[Pipeline] }
[Pipeline] // stage

ERROR: script returned exit code 1
Finished: FAILURE
"""


# ---------- 5. CLI entrypoint ----------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze a failed Jenkins pipeline log using LangChain + OpenAI."
    )
    parser.add_argument(
        "--build-url",
        type=str,
        help="Full Jenkins build URL (e.g. http://localhost:8080/job/my-pipeline/1)"
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Analyze a built-in sample Jenkins log instead of calling Jenkins"
    )

    args = parser.parse_args()

    if not args.build_url and not args.sample:
        parser.error("You must provide --build-url or --sample")

    if args.sample:
        log_text = SAMPLE_LOG
    else:
        jenkins_user = os.environ.get("JENKINS_USER")
        jenkins_token = os.environ.get("JENKINS_TOKEN")
        log_text = get_jenkins_log(args.build_url, jenkins_user, jenkins_token)

    try:
        analysis = analyze_log_text(log_text)
    except ValidationError as ve:
        print("Validation error parsing model output:", ve)
        return
    except Exception as e:
        print("Error analyzing log:", e)
        return

    print(json.dumps(analysis.model_json_schema(), indent=2))  # schema (for debug)
    print("\n=== PIPELINE ANALYSIS ===")
    print(json.dumps(analysis.model_dump(), indent=2))


if __name__ == "__main__":
    main()
