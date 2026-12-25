"""End-to-end AI NLU through a REAL local HTTP server.

Unlike tests/test_nlu_providers.py (httpx.MockTransport, which exercises
the full httpx client stack against a handler function), this test starts
a real TCP HTTP server speaking the OpenAI /chat/completions wire format
and runs ``build_plan_auto`` against it — proving the adapter issues
real HTTP requests and consumes real HTTP responses on a live socket.
The server is a stand-in for any OpenAI-compatible endpoint (vLLM,
LM Studio, llama.cpp server, OpenAI itself); no external network or API
key is involved.
"""

from __future__ import annotations

import asyncio
import json
import socketserver
import threading
from http.server import BaseHTTPRequestHandler

from datafactory.agent.nlu.planner import build_plan_auto
from datafactory.config import load_config

MISSION_JSON = json.dumps({
    "topic": "Python programming", "domain": "programming",
    "programming_language": "python",
    "difficulty": ["beginner_to_advanced"],
    "subtopics": ["Fundamentals and syntax", "Data types", "Control flow",
                  "Functions", "OOP", "Modules and packages", "Exceptions",
                  "File handling", "Testing", "Concurrency",
                  "Advanced topics", "Best practices"],
    "content_types": ["explanations", "coding_examples", "coding_questions",
                      "answers", "exercises"],
    "purpose": "AI training", "region": "", "audience": "",
    "natural_languages": ["en"], "requested_formats": [],
    "target_size": "", "quality_profile": "high", "confidence": 0.93,
    "needs_clarification": False, "clarification_question": "",
    "assumptions": []})


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path.endswith("/chat/completions")
        body = json.loads(self.rfile.read(
            int(self.headers["Content-Length"])))
        assert body["model"] == "mock-model-1"
        assert body["response_format"] == {"type": "json_object"}
        assert body["messages"][0]["role"] == "system"
        out = json.dumps({
            "model": "mock-model-1",
            "usage": {"prompt_tokens": 10, "completion_tokens": 200},
            "choices": [{"message": {"content": MISSION_JSON},
                         "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):  # silence
        pass


class _Server(socketserver.TCPServer):
    allow_reuse_address = True


def test_ai_plan_through_real_local_http_server(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "target_size: 5 MB\n"
        "ai:\n"
        "  enabled: true\n"
        "  provider: openai_compat\n"
        "  model: mock-model-1\n"
        "  timeout_seconds: 5\n"
        "  max_retries: 0\n")
    cfg = load_config(cfg_path)
    cfg.workdir = str(tmp_path / "w")

    server = _Server(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    cfg.ai.base_url = f"http://127.0.0.1:{port}/v1"
    try:
        plan, outcome = asyncio.run(build_plan_auto(
            "I want Python data beginner to advanced.", cfg))
    finally:
        server.shutdown()

    assert outcome.mode == "ai"
    assert outcome.provider == "openai_compat"
    assert outcome.model == "mock-model-1"
    assert outcome.ai_confidence == 0.93
    assert outcome.fallback_reason == ""
    assert plan.planner_meta["mode"] == "ai"
    assert plan.planner_meta["fallback_reason"] == ""
    assert plan.planner_meta["llm_assisted"] is True
    # the mission example understanding, mapped end to end
    assert plan.topic == "Python programming"
    assert plan.difficulty_levels == ["beginner", "intermediate", "advanced"]
    assert len(plan.subtopics) == 12
    assert plan.record_types == ["explanation", "code", "coding_qa", "qa"]
    assert plan.quality_profile == "strict"
    assert plan.purpose == "AI training"
    # mechanics regenerated deterministically from the AI understanding
    assert any(s.get("queries") for s in plan.subtopic_details)
    assert plan.providers, "engine providers must remain provider-driven"
