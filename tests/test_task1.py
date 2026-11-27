
"""
Unit tests for the ticket cleaning and NLP preprocessing script.

This file checks whether the main functions in task1_nlp_cleaner.py
work as expected with both valid and invalid inputs.

The tests cover duplicate removal, HTML cleaning, tokenization,
stop-word removal, stemming, keyword analysis and JSON file generation.
"""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from nltk.stem import PorterStemmer

from task1_nlp_cleaner import (
    DATA_DIR,
    analyze_tickets,
    clean_tickets,
    preprocess_text,
)


def make_ticket(ticket_id, query, category="IT"):
    """
    Create a sample support ticket for testing.

    This helper function avoids writing the same ticket structure
    repeatedly in different test cases.

    The default category is IT, and all sample tickets are marked as open.
    """
    return {
        "ticket_id": ticket_id,
        "category": category,
        "query": query,
        "status": "open",
    }


class TicketTests(unittest.TestCase):
    """
    Test the main features of the ticket cleaning and NLP script.

    Each test focuses on a specific feature or edge case to make it
    easier to identify which part of the program is not working.
    """

    def test_supplied_dataset(self):
        """
        Check whether the original assignment dataset is cleaned correctly.

        The dataset contains nine tickets, including duplicate and invalid
        records. After cleaning, only six valid tickets should remain.
        """

        # Load the original support ticket dataset from the data folder.
        tickets = json.loads(
            (DATA_DIR / "support_tickets.json").read_text(encoding="utf-8")
        )

        # Keep a separate copy to check that cleaning does not change
        # the original dataset.
        original = copy.deepcopy(tickets)

        cleaned = clean_tickets(tickets)

        # Three records should be removed from the original nine tickets.
        self.assertEqual(len(cleaned), 6)

        # Check that the correct tickets are kept in their original order.
        self.assertEqual(
            [t["ticket_id"] for t in cleaned],
            ["T-101", "T-102", "T-103", "T-105", "T-107", "T-108"],
        )

        # The cleaning function should not modify the original records.
        self.assertEqual(tickets, original)

        # Make sure HTML tags and unnecessary whitespace are removed.
        self.assertEqual(
            cleaned[0]["query"],
            "How do I reset my VPN password?? Urgent!!",
        )

    def test_first_occurrence_wins(self):
        """
        Check that the first ticket is kept when duplicate IDs are found.

        Even if two tickets have different queries, only the first
        occurrence should remain when their ticket IDs are the same.
        """

        # Create two tickets with the same ID but different queries.
        result = clean_tickets([
            make_ticket("1", "first"),
            make_ticket("1", "second"),
        ])

        # The first ticket should be kept and the duplicate removed.
        self.assertEqual(result[0]["query"], "first")
        self.assertEqual(len(result), 1)

    def test_invalid_first_occurrence_is_not_replaced(self):
        """
        Check what happens when the first occurrence of a ticket is invalid.

        The assignment requires keeping the first occurrence of each ID.
        If that record has an invalid query, a later duplicate should
        not be used to replace it.
        """

        tickets = [
            make_ticket("1", None),
            make_ticket("1", "valid"),
        ]

        # The first ticket is invalid, and the second is a duplicate.
        # Therefore, neither ticket should appear in the cleaned result.
        self.assertEqual(clean_tickets(tickets), [])

    def test_invalid_queries(self):
        """
        Check that tickets with unusable queries are removed.

        This includes missing values, empty strings, whitespace,
        HTML-only content and non-string values.
        """

        queries = [
            None,
            "",
            "  \t\n",
            "<br><p></p>",
            42,
        ]

        # Give each query a different ID so this test checks invalid
        # queries independently of duplicate removal.
        tickets = [
            make_ticket(str(i), q)
            for i, q in enumerate(queries)
        ]

        # None of these queries contains usable text.
        self.assertEqual(clean_tickets(tickets), [])

    def test_html_and_entities(self):
        """
        Check that HTML tags and HTML entities are handled correctly.

        Removing HTML should not join separate words together.
        HTML entities such as &amp; should also be converted
        into their readable characters.
        """

        tickets = [
            make_ticket("1", "VPN<br>reset &amp; <b>help</b>")
        ]

        result = clean_tickets(tickets)

        # The HTML tags should disappear, but the readable text
        # and correct spacing should remain.
        self.assertEqual(
            result[0]["query"],
            "VPN reset & help",
        )

    def test_tokenization_and_negation(self):
        """
        Check lowercasing, tokenization and stop-word removal.

        Negative words such as 'cannot' are kept because removing
        them could change the meaning of a support ticket.
        """

        # Punctuation and underscores should separate words,
        # while numbers and meaningful words should be preserved.
        self.assertEqual(
            preprocess_text("I cannot connect to Wi-Fi_6!"),
            ["cannot", "connect", "wi", "fi", "6"],
        )

        # A sentence containing only stop words should produce
        # an empty list after preprocessing.
        self.assertEqual(
            preprocess_text("the IS my and"),
            [],
        )

    def test_optional_stemming(self):
        """
        Check that the optional Porter stemming feature works correctly.

        Stemming reduces related word forms to common stems,
        which can help with keyword matching and text analysis.
        """

        stemmer = PorterStemmer()

        # Plural words should be reduced to their common stems.
        self.assertEqual(
            preprocess_text("days tickets", stemmer),
            ["day", "ticket"],
        )

    def test_analysis_and_output(self):
        """
        Check the complete ticket analysis and JSON output process.

        This test verifies category counts, keyword frequencies,
        generated tokens, saved records and printed terminal output.
        """

        # Load the original dataset for an end-to-end analysis test.
        tickets = json.loads(
            (DATA_DIR / "support_tickets.json").read_text(encoding="utf-8")
        )

        # Use a temporary folder so the test does not overwrite
        # the actual cleaned_tickets.json file in the project.
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "cleaned.json"

            # Capture terminal output so it can be checked without
            # printing unnecessary messages during the test run.
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                counts, top = analyze_tickets(
                    clean_tickets(tickets),
                    output_path=output,
                )

            # Check the number of valid tickets in each department.
            self.assertEqual(
                counts,
                {"IT": 3, "HR": 2, "Finance": 1},
            )

            # Keywords should be sorted by frequency, with alphabetical
            # ordering used when two words have the same frequency.
            self.assertEqual(
                top,
                [
                    ("days", 2),
                    ("vpn", 2),
                    ("cannot", 1),
                    ("company", 1),
                    ("connect", 1),
                ],
            )

            # Read the generated JSON file to verify its contents.
            saved = json.loads(
                output.read_text(encoding="utf-8")
            )

            # All six valid tickets should be present in the saved file.
            self.assertEqual(len(saved), 6)

            # Check that the first ticket contains the expected NLP tokens.
            self.assertEqual(
                saved[0]["tokens"],
                ["reset", "vpn", "password", "urgent"],
            )

            # Confirm that the keyword summary is printed to the terminal.
            self.assertIn(
                "Top 5 keywords",
                stream.getvalue(),
            )

    def test_empty_analysis(self):
        """
        Check that the analysis function can handle an empty dataset.

        An empty list should produce empty statistics and an empty
        JSON file instead of causing an error.
        """

        # Keep test-generated files separate from the actual project data.
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "cleaned.json"

            # Hide terminal messages while checking the returned values.
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    analyze_tickets([], output_path=output),
                    ({}, []),
                )

            # The generated JSON file should contain an empty list.
            self.assertEqual(
                json.loads(output.read_text()),
                [],
            )


# Run the tests directly when this file is executed as a script.
# This block does not run when the file is imported by another module.
if __name__ == "__main__":
    unittest.main()
