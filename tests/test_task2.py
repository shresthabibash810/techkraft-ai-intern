
"""
Unit tests for the API client.

This file checks whether the API client can retrieve posts, format
the returned data and handle different types of failures.

Mock responses are used instead of real API requests so that the
tests can run without an internet connection. This also makes it
easier to reproduce errors and check the fallback mechanism.
"""

import unittest
from unittest.mock import Mock, patch

import requests

from task2_api_client import API_URL, fetch_posts, format_post


def sample_posts():
    """
    Create seven sample posts for testing the API client.

    The posts follow the structure returned by JSONPlaceholder.
    Extra spaces and line breaks are included to check whether
    the formatting function cleans the text correctly.

    Seven posts are provided to verify that the API client
    selects only the first five.
    """

    return [
        {
            "id": i,
            "title": f" Post {i} ",
            "body": "One two\nthree ",
        }
        for i in range(1, 8)
    ]


def mock_response(payload=None, status=200):
    """
    Create a fake HTTP response without contacting a real server.

    The payload represents the JSON data returned by the API,
    while the status represents the HTTP response code.

    By default, the response uses status code 200, which
    represents a successful HTTP request.
    """

    # Use requests.Response as a reference for the mock object
    # so it follows the interface of a real HTTP response.
    response = Mock(spec=requests.Response)

    response.status_code = status

    # Return the supplied payload whenever response.json() is called.
    response.json.return_value = payload

    return response


class APITests(unittest.TestCase):
    """
    Test the main features of the API client.

    These tests cover successful requests, document formatting,
    network errors, HTTP errors, invalid JSON and unexpected data.

    Each test checks a separate behaviour to make problems
    easier to identify and fix.
    """

    def assert_fallback(self, docs):
        """
        Check whether the fallback documents have the correct structure.

        This helper is reused across failure tests because every
        failed API request should return the same type of fallback data.
        """

        # The assignment requires exactly two mock documents
        # whenever the API request fails.
        self.assertEqual(len(docs), 2)

        for doc in docs:

            # Fallback documents should have the same fields
            # as documents returned by a successful API request.
            self.assertEqual(
                set(doc),
                {"doc_id", "title", "content", "word_count"},
            )

            # Negative IDs help distinguish mock documents
            # from the positive IDs used by the sample API.
            self.assertLess(doc["doc_id"], 0)

            # Clearly label mock documents so they are not
            # mistaken for real API data.
            self.assertTrue(
                doc["title"].startswith("Mock document:")
            )

            # Make sure the stored word count matches the
            # actual number of words in the document.
            self.assertEqual(
                doc["word_count"],
                len(doc["content"].split()),
            )

    def test_format_post(self):
        """
        Check whether a raw API post is formatted correctly.

        The function should rename the ID field, remove extra
        spaces from the title, replace line breaks with spaces
        and calculate the correct word count.
        """

        # Take the first sample post and compare its formatted
        # result with the expected document.
        self.assertEqual(
            format_post(sample_posts()[0]),
            {
                "doc_id": 1,
                "title": "Post 1",
                "content": "One two three",
                "word_count": 3,
            },
        )

    @patch("task2_api_client.requests.get")
    def test_success_first_five_posts_and_timeout(self, get):
        """
        Check whether a successful API request works as expected.

        The API client should retrieve only the first five posts,
        use the correct endpoint, apply a ten-second timeout
        and record useful log messages.
        """

        # Replace the real API response with seven sample posts.
        response = mock_response(sample_posts())
        get.return_value = response

        # Capture the log messages while the API client runs
        # so they can be checked later.
        with self.assertLogs(
            "task2_api_client", level="INFO"
        ) as logs:
            documents = fetch_posts()

        # Make sure the API is called once using the correct
        # URL and the expected timeout.
        get.assert_called_once_with(API_URL, timeout=10)

        # Confirm that the client checks the HTTP response status
        # before processing the returned data.
        response.raise_for_status.assert_called_once()

        # Although seven posts are available, only the first
        # five should appear in the final result.
        self.assertEqual(
            [doc["doc_id"] for doc in documents],
            [1, 2, 3, 4, 5],
        )

        # Check that the word count is calculated correctly.
        self.assertEqual(documents[0]["word_count"], 3)

        # Verify that the request start and successful completion
        # are both recorded in the application logs.
        self.assertIn("Starting GET", " ".join(logs.output))

        self.assertIn(
            "Request succeeded",
            " ".join(logs.output),
        )

    @patch("task2_api_client.requests.get")
    def test_network_errors(self, get):
        """
        Check how the API client behaves when a request fails.

        This test simulates a timeout, a connection failure
        and an invalid URL without making real network requests.

        In every case, the program should return fallback
        documents instead of crashing.
        """

        errors = [
            requests.exceptions.Timeout("slow"),
            requests.exceptions.ConnectionError("offline"),
            requests.exceptions.InvalidURL("bad URL"),
        ]

        # Run the same test for each type of request error.
        for error in errors:

            # Subtests identify which specific error failed
            # if one of the scenarios does not work correctly.
            with self.subTest(error=type(error).__name__):

                # Raise the selected exception whenever
                # requests.get() is called.
                get.side_effect = error

                # Capture warning and error messages while
                # checking the returned fallback documents.
                with self.assertLogs(
                    "task2_api_client", level="WARNING"
                ) as logs:
                    self.assert_fallback(fetch_posts())

                # Make sure the application informs the user
                # that mock fallback documents are being used.
                self.assertIn(
                    "fallback documents",
                    " ".join(logs.output),
                )

    @patch("task2_api_client.requests.get")
    def test_http_failure(self, get):
        """
        Check how the API client handles an HTTP 404 error.

        A 404 response means that the requested resource
        could not be found on the server.

        The client should handle the error and return two
        fallback documents.
        """

        # Create a mock response with HTTP status code 404.
        response = mock_response(status=404)

        # Simulate the HTTPError that a real response would
        # raise when raise_for_status() is called.
        response.raise_for_status.side_effect = (
            requests.exceptions.HTTPError("404 Not Found")
        )

        get.return_value = response

        # Use a sample invalid endpoint to test the failure path.
        # No real request is sent because requests.get() is patched.
        with self.assertLogs(
            "task2_api_client", level="WARNING"
        ):
            self.assert_fallback(
                fetch_posts("https://example.invalid/posts")
            )

    @patch("task2_api_client.requests.get")
    def test_non_200_success_status(self, get):
        """
        Check that the client rejects an unexpected HTTP status.

        HTTP 204 means the request was successful but there
        is no response content.

        Since this assignment expects an HTTP 200 response
        containing posts, status code 204 should trigger
        the fallback mechanism.
        """

        # Even though raise_for_status() would not normally
        # reject a 204 response, the client must check that
        # the status code is exactly 200.
        get.return_value = mock_response(
            sample_posts(),
            status=204,
        )

        with self.assertLogs(
            "task2_api_client", level="WARNING"
        ):
            self.assert_fallback(fetch_posts())

    @patch("task2_api_client.requests.get")
    def test_invalid_json(self, get):
        """
        Check what happens when the API returns invalid JSON.

        A server may return HTTP 200 but still provide content
        that cannot be converted into valid JSON.

        The client should catch the decoding error and
        return fallback documents.
        """

        response = mock_response()

        # Simulate an error when response.json() tries
        # to decode an invalid response body.
        response.json.side_effect = (
            requests.exceptions.JSONDecodeError(
                "bad JSON",
                "x",
                0,
            )
        )

        get.return_value = response

        # Confirm that invalid JSON is handled without
        # stopping the rest of the program.
        with self.assertLogs(
            "task2_api_client", level="WARNING"
        ):
            self.assert_fallback(fetch_posts())

    @patch("task2_api_client.requests.get")
    def test_unexpected_payloads(self, get):
        """
        Check whether the API client rejects unexpected response data.

        A successful HTTP request does not always mean the
        returned data has the correct structure.

        This test covers empty responses, insufficient posts,
        missing fields and incorrect data types.
        """

        cases = [
            # A dictionary instead of the expected list of posts.
            {"posts": []},

            # An empty list containing no documents.
            [],

            # Only four posts instead of the required five.
            sample_posts()[:4],

            # Five invalid records containing None.
            [None] * 5,

            # Records with missing title and body fields.
            [{"id": 1}] * 5,

            # Records containing an invalid title data type.
            [
                {
                    "id": 1,
                    "title": None,
                    "body": "x",
                }
            ] * 5,
        ]

        # Test every invalid payload separately.
        for payload in cases:

            with self.subTest(payload=payload):

                # Return the current invalid payload as if
                # it came from the external API.
                get.return_value = mock_response(payload)

                # The client should detect the invalid data,
                # log the problem and return fallback documents.
                with self.assertLogs(
                    "task2_api_client", level="WARNING"
                ):
                    self.assert_fallback(fetch_posts())


# Run the tests when this file is executed directly.
# This does not run automatically when the file is imported.
if __name__ == "__main__":
    unittest.main()
