import asyncio
import json
import os
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Literal

import dotenv
import nebius_serverless as ns
from pydantic import BaseModel, model_validator
from pydantic_ai import Agent, BinaryContent, ModelRetry

# 1. Path, .env, and Windows certifi shim setup
CODE = Path(__file__).resolve().parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

dotenv.load_dotenv(CODE / ".env", override=True)

(CODE / "certifi_win32.py").write_text(
    "import types, certifi\n"
    "where = certifi.where\n"
    "generate_pem = lambda: None\n"
    "wincerts = types.SimpleNamespace(where=certifi.where, generate_pem=generate_pem)\n",
    encoding="utf-8",
)
sys.modules.pop("certifi_win32", None)

from agent_utils import NamedCallback, lesson_model, token_factory_model
from gpu_utils import s3

# 2. Your Homework 1 idiom flashcard brief
IDIOM_BRIEF = """
Idea: Visual mnemonic illustration for the German word "Fernweh" (longing for distant places) —
a vintage suitcase with small wings beside a glowing brass compass on a misty hill at sunrise,
flat editorial vector illustration on warm cream paper, centered composition, clean lines.

Must show: a vintage suitcase, a compass, warm sunrise sky
Must not show: readable text or letters, people or faces, watermarks or logos
""".strip()


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def check_retry(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("RETRY requires problems and a prompt fix.")
        return self


flashcard_judge = Agent(
    model=token_factory_model("zai-org/GLM-5.3-Flash"),
    name="flashcard_judge",
    output_type=Review,
    instructions=(
        f"Review flashcard art against this brief:\n{IDIOM_BRIEF}\n\n"
        "PASS only if all Must show items are clearly visible and zero Must not show items appear."
    ),
)

# 3. Spot L40S Job tool (generates up to 3 prompt variations in 1 startup)
FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}
hw1_jobs = []
generated_cards = []  # (path, prompt)
reviews_by_path = {}  # path -> Review


def cancel_job(job) -> bool:
    """Cancel a Job via the Python SDK without needing the Nebius CLI."""
    job.get(quiet=True)
    if job.status in FINAL:
        return False
    job.cancel()
    return True

def is_preempted(job) -> bool:
    """Return True if Nebius reclaimed the spot GPU."""
    status = job.record.get("status") or {}
    details = status.get("state_details") or {}
    return details.get("code") == "Preempted" or "Preempted" in str(details.get("message", ""))


def generate_idiom_art(prompts: list[str]) -> list[str]:
    """Generate 1 to 3 idiom illustration options in a single spot L40S Job."""
    if not 1 <= len(prompts) <= 3:
        raise ModelRetry("Send 1 to 3 prompts.")

    name = f"idiom-{datetime.now():%Y%m%d-%H%M%S}"
    local = CODE / "out" / "idiom" / name
    local.mkdir(parents=True, exist_ok=True)
    req = local / "request.json"
    req.write_text(
        json.dumps(
            {
                "kind": "images",
                "prompts": prompts,
                "width": 512,
                "height": 512,
                "out": f"/data/jobs/{name}",
            }
        ),
        encoding="utf-8",
    )

    for attempt in (1, 2):  # Retry once if Nebius reclaims the spot GPU (Lesson 2.3)
        job = ns.Job(
            name=f"{name}-{attempt}",
            image="docker.io/mnrozhkov/santa-worker:v0.1.0",
            command=["python", "/job/job_gen.py", "/job/request.json"],
            gpu="l40s",
            pricing="spot",  # If spot preempts twice, switch to "on-demand" (~$0.08 total)
            timeout="20m",
            disk="200Gi",
            volumes=[f"s3://{os.environ['BUCKET']}:/data"],
            inject_files=[
                f"{(CODE / 'job_gen.py').resolve()}:/job/job_gen.py",
                f"{req.resolve()}:/job/request.json",
            ],
        ).create()
        hw1_jobs.append(job)
        job.wait()

        if not is_preempted(job):
            break
        print(f"Job {job.id} was preempted by Nebius: retrying once...")

    if job.status != "COMPLETED":
        raise RuntimeError(f"Job {job.id} ended {job.status}")

    paths = []
    for i in range(len(prompts)):
        fn = f"image-{i}.png"
        dst = local / fn
        try:
            s3("cp", f"s3://{os.environ['BUCKET']}/jobs/{name}/{fn}", str(dst))
        except Exception as exc:
            raise RuntimeError(
                f"Job succeeded, but S3 download failed ({exc}). "
                f"Download image-0..{len(prompts)-1}.png from bucket '{os.environ['BUCKET']}/jobs/{name}/' into '{local}'."
            ) from exc
        paths.append(str(dst))

    generated_cards.extend(zip(paths, prompts, strict=True))
    return paths


async def review_flashcard(path: str) -> Review:
    """Review a generated flashcard illustration against IDIOM_BRIEF."""
    img = BinaryContent(data=Path(path).read_bytes(), media_type="image/png")
    review = (await flashcard_judge.run(["Review this flashcard illustration.", img])).output
    reviews_by_path[path] = review
    return review


flashcard_agent = Agent(
    model=lesson_model(),
    name="flashcard_agent",
    tools=[generate_idiom_art, review_flashcard],
    instructions=(
        "Write 3 distinct visual prompts for the user's idiom brief, call generate_idiom_art once, "
        "review every returned image with review_flashcard, and report which images passed or failed and why."
    ),
)


async def main() -> None:
    try:
        res = await flashcard_agent.run(
            IDIOM_BRIEF, event_stream_handler=NamedCallback(flashcard_agent)
        )
        print("\n--- AGENT SUMMARY ---")
        print(res.output)
    finally:
        for j in hw1_jobs:
            cancel_job(j)

    print("\n--- JUDGE REVIEWS ---")
    for path, review in reviews_by_path.items():
        print(f"{Path(path).name}: {review.verdict}")
        if review.problems:
            print(f"  Problems: {', '.join(review.problems)}")
        if review.fix:
            print(f"  Fix: {review.fix}")


if __name__ == "__main__":
    asyncio.run(main())