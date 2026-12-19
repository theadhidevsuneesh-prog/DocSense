import json
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from docsense import Index, answer, evaluate
from docsense.answer import UNKNOWN
from docsense.index import chunk_document, words
from docsense.server import make_server

ROOT = Path(__file__).resolve().parent.parent


def start(test, server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


class DocSenseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Index.from_folder(ROOT / "sample_docs")

    def test_chunks_keep_headings_and_line_numbers(self):
        chunks = chunk_document("a.md", "# T\n\nfirst\nstill first\n\n## U\nsecond")
        self.assertEqual([(c.heading, c.line, c.text) for c in chunks],
                         [("T", 3, "first still first"), ("U", 7, "second")])

    def test_word_forms_match(self):
        self.assertEqual(words("deployments deployed deploy"), ["deployment", "deploy", "deploy"])
        self.assertEqual(words("approve approved approves"), ["approv"] * 3)

    def test_answers_cite_the_source(self):
        result = answer(self.index, "What is the hotel limit per night?")
        self.assertIn("6000 rupees", result["answer"])
        self.assertIn("[expenses.md:", result["answer"])

    def test_refuses_when_the_documents_do_not_say(self):
        self.assertEqual(answer(self.index, "Where is the cafeteria menu?")["answer"], UNKNOWN)
        self.assertEqual(answer(self.index, "")["answer"], UNKNOWN)
        self.assertEqual(answer(Index([]), "anything")["answer"], UNKNOWN)

    def test_quality_does_not_regress(self):
        cases = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))
        report = evaluate(self.index, cases)
        self.assertGreaterEqual(report["hit@3"], 0.9, report["failures"])
        self.assertGreaterEqual(report["answer_accuracy"], 0.8, report["failures"])
        self.assertGreaterEqual(report["refusal_accuracy"], 0.6, report["failures"])

    def test_local_model_receives_sources(self):
        prompts = []

        class FakeOllama(BaseHTTPRequestHandler):
            def do_POST(self):
                prompts.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                body = json.dumps({"response": "24 days [leave.md:5]"}).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        url = start(self, HTTPServer(("127.0.0.1", 0), FakeOllama))
        result = answer(self.index, "How many days of annual leave?", "test-model", url=url)
        self.assertEqual(result["answer"], "24 days [leave.md:5]")
        self.assertIn("24 days of paid annual leave", prompts[0]["prompt"])

    def test_web_api(self):
        base = start(self, make_server(self.index, port=0))
        with urllib.request.urlopen(base + "/api/ask?q=how+long+must+passwords+be") as response:
            self.assertIn("14 characters", json.load(response)["answer"])


if __name__ == "__main__":
    unittest.main()
