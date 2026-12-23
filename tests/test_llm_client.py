"""Unit tests for llm_client.py using a local mock llama-server HTTP endpoint."""

import base64
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import SYSTEM_PROMPT, chat, health, image_message, infer_gui


class _MockLlamaHandler(BaseHTTPRequestHandler):
    last_body = None

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            payload = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            _MockLlamaHandler.last_body = json.loads(raw.decode("utf-8"))
            resp = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '<think>目标控件“设置”位于屏幕右上角。</think><answer>{"action": "click", "point": [900, 100]}</answer>',
                        }
                    }
                ],
                "timings": {
                    "cache_n": 42,
                    "prompt_n": 400,
                    "prompt_ms": 1234.5,
                    "predicted_n": 28,
                    "predicted_ms": 456.7,
                },
            }
            payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()


class TestLLMClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_health_ok(self):
        ok, body = health(self.base_url)
        self.assertTrue(ok)
        self.assertIn("ok", body)

    def test_image_message_format(self):
        fake_png = b"\x89PNG\r\n\x1a\nFAKE"
        msg = image_message(fake_png, "请点击目标控件：设置")
        self.assertEqual(msg["role"], "user")
        self.assertEqual(msg["content"][0]["type"], "image_url")
        expected_uri = "data:image/png;base64," + base64.b64encode(fake_png).decode("ascii")
        self.assertEqual(msg["content"][0]["image_url"]["url"], expected_uri)
        self.assertEqual(msg["content"][1], {"type": "text", "text": "请点击目标控件：设置"})

    def test_infer_gui_and_grammar_and_timings(self):
        fake_png = b"\x89PNGTEST"
        grammar = 'root ::= "ok"'
        content, timings, elapsed = infer_gui(
            fake_png,
            "设置",
            grammar=grammar,
            max_tokens=96,
            base_url=self.base_url,
        )
        self.assertIn('<answer>{"action": "click", "point": [900, 100]}</answer>', content)
        self.assertEqual(timings["cache_n"], 42)
        self.assertEqual(timings["prompt_ms"], 1234.5)
        self.assertEqual(timings["predicted_ms"], 456.7)
        self.assertGreaterEqual(elapsed, 0.0)

        sent = _MockLlamaHandler.last_body
        self.assertEqual(sent["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual(sent["messages"][1]["content"][1]["text"], "请点击目标控件：设置")
        self.assertEqual(sent["grammar"], grammar)
        self.assertEqual(sent["max_tokens"], 96)
        self.assertTrue(sent["cache_prompt"])
        self.assertEqual(sent["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
