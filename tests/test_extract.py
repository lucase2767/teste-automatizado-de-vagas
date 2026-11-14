from automate_job.extract import (
    extract_requirements,
    extract_requirements_heuristic,
    requirement_text,
)
from automate_job.schemas import RequirementKind
from conftest import DATA, FakeLLM


def test_heuristic_reads_requirement_sections_and_skips_the_rest():
    job = (DATA / "samples" / "job_ml_engineer_en.md").read_text(encoding="utf-8")
    reqs = extract_requirements_heuristic(job)
    assert [r.id for r in reqs] == [f"r{i}" for i in range(1, 9)]
    assert [r.text for r in reqs if r.kind is RequirementKind.nice] == [
        "Experience with LLMs or retrieval-augmented generation",
        "Kubernetes experience",
        "Portuguese or Spanish",
    ]
    texts = " ".join(r.text for r in reqs)
    assert "Solid Python skills" in texts
    assert "platform engineers" not in texts  # "What you will do" is not a requirement
    assert "Learning budget" not in texts


def test_heuristic_falls_back_to_all_bullets_without_headings():
    reqs = extract_requirements_heuristic("We need:\n* Python\n* SQL\n* Python\n")
    assert [r.text for r in reqs] == ["Python", "SQL"]  # duplicates removed
    assert all(r.kind is RequirementKind.must for r in reqs)


def test_llm_extraction_assigns_ids_and_drops_empty_items():
    llm = FakeLLM(
        {
            "extract": [
                {
                    "requirements": [
                        {"text": " Python ", "kind": "must"},
                        {"text": "", "kind": "must"},
                        {"text": "Docker", "kind": "nice"},
                    ]
                }
            ]
        }
    )
    reqs = extract_requirements("Vaga: Python obrigatório, Docker desejável.", llm)
    assert [(r.id, r.text, r.kind.value) for r in reqs] == [
        ("r1", "Python", "must"),
        ("r2", "Docker", "nice"),
    ]


def test_requirement_text_drops_duties_and_benefits():
    job = (DATA / "samples" / "job_ai_engineer_pt.md").read_text(encoding="utf-8")
    text = requirement_text(job)
    assert "Experiência com Python" in text and "Kubernetes" in text
    for removed in ("Desenvolver e manter pipelines", "Trabalho remoto", "Buscamos uma pessoa"):
        assert removed not in text
    assert requirement_text("Python, SQL e Docker.") == "Python, SQL e Docker."


def test_llm_sees_only_requirement_sections_and_labels_are_stripped():
    job = (DATA / "samples" / "job_ai_engineer_pt.md").read_text(encoding="utf-8")
    llm = FakeLLM(
        {
            "extract": [
                {
                    "requirements": [
                        {"text": "Conhecimento em Kubernetes (diferencial)", "kind": "nice"},
                        {"text": "Python (obrigatório)", "kind": "must"},
                    ]
                }
            ]
        }
    )
    reqs = extract_requirements(job, llm)
    assert [r.text for r in reqs] == ["Conhecimento em Kubernetes", "Python"]
    assert "Acompanhar a qualidade" not in llm.calls[0][1]
