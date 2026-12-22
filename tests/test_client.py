import json
import unittest
from unittest.mock import patch

from rollout_bench.client import Client, parse_stream


def stream(chunks, total, finish="length", details=None):
    for chunk in chunks:
        choice = {"token_ids": chunk}
        yield b"data: " + json.dumps({"choices": [choice]}).encode()
        yield b"\n"
    yield b"data: " + json.dumps({"choices": [{"finish_reason": finish}]}).encode()
    yield b"data: " + json.dumps({"usage": {"prompt_tokens": 2, "completion_tokens": total,
                                            "prompt_tokens_details": details}}).encode()
    yield b"data: [DONE]\n"


class ClientTests(unittest.TestCase):
    @patch("rollout_bench.client.time.perf_counter", side_effect=[2.5, 2.75])
    def test_ttft_first_id_and_mean_token_time(self, _):
        chunks = stream([[], [4], [1, 2]], 3, details={"cached_tokens": 1})
        item = parse_stream(chunks, 2, [7, 8], 3, True, True)
        self.assertEqual(item.ids, [4, 1, 2])
        self.assertEqual(item.ttft_ms, 500)
        self.assertEqual(item.tpot_ms, 125)
        self.assertEqual(item.cached_tokens, 1)

    def test_early_end_and_unknown_cache(self):
        for enabled in [False, True]:
            item = parse_stream(stream([[5]], 1, "stop"), 0, [1, 2], 3, False, enabled)
            self.assertIsNone(item.tpot_ms)
            self.assertEqual(item.cached_tokens, 0 if enabled else None)
        with self.assertRaises(ValueError):
            parse_stream(stream([[5]], 1, "stop"), 0, [1, 2], 3, True, True)

    def test_invalid_responses(self):
        for records in [list(stream([[1]], 1))[:-1], stream([[1]], 2),
                        [b'data: {"error":{"message":"failed"}}'],
                        stream([[1]], 1, "abort"), stream([], 0),
                        stream([[1]], 1, details={"cached_tokens": 3})]:
            with self.assertRaises((RuntimeError, ValueError)):
                parse_stream(records, 0, [1, 2], 1, True, True)

    def test_invalid_service_root(self):
        for url in ("https://user:key@example.org", "file:///test", "http://localhost?secret=x"):
            with self.assertRaises(ValueError):
                Client(url)
