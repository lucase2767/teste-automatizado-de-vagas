from automate_job.config import load_settings, read_dotenv


def test_dotenv_is_parsed(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "LLM_BASE_URL=http://localhost:11434/v1\n"
        'export LLM_MODEL = "qwen:8b"\n'
        "EMBED_MODEL=bge-m3   # multilingual\n"
        "\n"
        "not a setting\n",
        encoding="utf-8",
    )
    assert read_dotenv(env) == {
        "LLM_BASE_URL": "http://localhost:11434/v1",
        "LLM_MODEL": "qwen:8b",
        "EMBED_MODEL": "bge-m3",
    }
    assert read_dotenv(tmp_path / "missing.env") == {}


def test_real_environment_overrides_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("LLM_MODEL=from-file\nTOP_K=7\nLLM_CRITIC=false\n", encoding="utf-8")
    monkeypatch.delenv("TOP_K", raising=False)
    monkeypatch.delenv("LLM_CRITIC", raising=False)
    monkeypatch.setenv("LLM_MODEL", "from-env")
    settings = load_settings(env)
    assert settings.llm_model == "from-env"
    assert settings.top_k == 7
    assert settings.llm_critic is False


def test_sampling_settings(tmp_path, monkeypatch):
    for key in ("LLM_TEMPERATURE", "LLM_TOP_P", "LLM_MAX_TOKENS", "ASSESS_BATCH_SIZE"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_TEMPERATURE=0.7\nLLM_TOP_P=0.8\nLLM_PROMPT_SUFFIX=/no_think\n")
    s = load_settings(env)
    assert (s.llm_temperature, s.llm_top_p, s.llm_presence_penalty) == (0.7, 0.8, None)
    assert (s.llm_max_tokens, s.assess_batch_size, s.llm_prompt_suffix) == (2048, 3, "/no_think")
    defaults = load_settings(tmp_path / "none.env")
    assert defaults.llm_temperature == 0.0 and defaults.llm_top_p is None


def test_critic_client_configuration():
    from automate_job.config import Settings
    from automate_job.llm import build_critic
    from automate_job.observability import Tracer

    tracer = Tracer()
    assert build_critic(Settings(llm_base_url="http://local/v1"), tracer) is None
    same_server = build_critic(
        Settings(llm_base_url="http://local/v1", llm_api_key="k1", critic_model="big"), tracer
    )
    assert same_server.model == "big"
    assert str(same_server._http.base_url).rstrip("/") == "http://local/v1"
    assert same_server.sampling["temperature"] == 0.0
    external = build_critic(
        Settings(
            llm_base_url="http://local/v1",
            critic_base_url="https://api.example.com/v1",
            critic_api_key="k2",
            critic_model="hosted",
        ),
        tracer,
    )
    assert str(external._http.base_url).rstrip("/") == "https://api.example.com/v1"
    assert external._http.headers["Authorization"] == "Bearer k2"


def test_gemini_style_critic_settings(tmp_path, monkeypatch):
    from automate_job.llm import build_critic
    from automate_job.observability import Tracer

    for key in ("CRITIC_BASE_URL", "CRITIC_MODEL", "CRITIC_TEMPERATURE", "CRITIC_MAX_TOKENS"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "LLM_BASE_URL=http://localhost:11434/v1\n"
        "LLM_MODEL=local\n"
        "LLM_MAX_TOKENS=2048\n"
        "CRITIC_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai\n"
        "CRITIC_API_KEY=key\n"
        "CRITIC_MODEL=gemini-x\n"
        "CRITIC_TEMPERATURE=1.0\n"
        "CRITIC_REASONING_EFFORT=low\n"
    )
    critic = build_critic(load_settings(env), Tracer())
    assert critic.sampling == {"temperature": 1.0, "reasoning_effort": "low"}  # no max_tokens
    assert critic.json_mode == "json_object"
