import unittest
from unittest.mock import Mock, patch

import requests

from task2_api_client import API_URL, fetch_posts, format_post


def sample_posts():
    return [{"id": i, "title": f" Post {i} ", "body": "One two\nthree "} for i in range(1, 8)]


def mock_response(payload=None, status=200):
    response = Mock(spec=requests.Response)
    response.status_code = status
    response.json.return_value = payload
    return response


class APITests(unittest.TestCase):
    def assert_fallback(self, docs):
        self.assertEqual(len(docs), 2)
        for doc in docs:
            self.assertEqual(set(doc), {"doc_id", "title", "content", "word_count"})
            self.assertLess(doc["doc_id"], 0)
            self.assertTrue(doc["title"].startswith("Mock document:"))
            self.assertEqual(doc["word_count"], len(doc["content"].split()))

    def test_format_post(self):
        self.assertEqual(format_post(sample_posts()[0]), {
            "doc_id": 1, "title": "Post 1", "content": "One two three", "word_count": 3,
        })

    @patch("task2_api_client.requests.get")
    def test_success_first_five_posts_and_timeout(self, get):
        response = mock_response(sample_posts())
        get.return_value = response
        with self.assertLogs("task2_api_client", level="INFO") as logs:
            documents = fetch_posts()
        get.assert_called_once_with(API_URL, timeout=10)
        response.raise_for_status.assert_called_once()
        self.assertEqual([doc["doc_id"] for doc in documents], [1, 2, 3, 4, 5])
        self.assertEqual(documents[0]["word_count"], 3)
        self.assertIn("Starting GET", " ".join(logs.output))
        self.assertIn("Request succeeded", " ".join(logs.output))

    @patch("task2_api_client.requests.get")
    def test_network_errors(self, get):
        errors = [requests.exceptions.Timeout("slow"), requests.exceptions.ConnectionError("offline"), requests.exceptions.InvalidURL("bad URL")]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                get.side_effect = error
                with self.assertLogs("task2_api_client", level="WARNING") as logs:
                    self.assert_fallback(fetch_posts())
                self.assertIn("fallback documents", " ".join(logs.output))

    @patch("task2_api_client.requests.get")
    def test_http_failure(self, get):
        response = mock_response(status=404)
        response.raise_for_status.side_effect = requests.exceptions.HTTPError("404 Not Found")
        get.return_value = response
        with self.assertLogs("task2_api_client", level="WARNING"):
            self.assert_fallback(fetch_posts("https://example.invalid/posts"))

    @patch("task2_api_client.requests.get")
    def test_non_200_success_status(self, get):
        get.return_value = mock_response(sample_posts(), status=204)
        with self.assertLogs("task2_api_client", level="WARNING"):
            self.assert_fallback(fetch_posts())

    @patch("task2_api_client.requests.get")
    def test_invalid_json(self, get):
        response = mock_response()
        response.json.side_effect = requests.exceptions.JSONDecodeError("bad JSON", "x", 0)
        get.return_value = response
        with self.assertLogs("task2_api_client", level="WARNING"):
            self.assert_fallback(fetch_posts())

    @patch("task2_api_client.requests.get")
    def test_unexpected_payloads(self, get):
        cases = [{"posts": []}, [], sample_posts()[:4], [None] * 5,
                 [{"id": 1}] * 5, [{"id": 1, "title": None, "body": "x"}] * 5]
        for payload in cases:
            with self.subTest(payload=payload):
                get.return_value = mock_response(payload)
                with self.assertLogs("task2_api_client", level="WARNING"):
                    self.assert_fallback(fetch_posts())


if __name__ == "__main__":
    unittest.main()
