import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from nltk.stem import PorterStemmer

from task1_nlp_cleaner import DATA_DIR, analyze_tickets, clean_tickets, preprocess_text


def make_ticket(ticket_id, query, category="IT"):
    return {"ticket_id": ticket_id, "category": category, "query": query, "status": "open"}


class TicketTests(unittest.TestCase):
    def test_supplied_dataset(self):
        tickets = json.loads((DATA_DIR / "support_tickets.json").read_text(encoding="utf-8"))
        original = copy.deepcopy(tickets)
        cleaned = clean_tickets(tickets)
        self.assertEqual(len(cleaned), 6)``
        self.assertEqual([t["ticket_id"] for t in cleaned], ["T-101", "T-102", "T-103", "T-105", "T-107", "T-108"])
        self.assertEqual(tickets, original)
        self.assertEqual(cleaned[0]["query"], "How do I reset my VPN password?? Urgent!!")

    def test_first_occurrence_wins(self):
        result = clean_tickets([make_ticket("1", "first"), make_ticket("1", "second")])
        self.assertEqual(result[0]["query"], "first")
        self.assertEqual(len(result), 1)

    def test_invalid_first_occurrence_is_not_replaced(self):
        self.assertEqual(clean_tickets([make_ticket("1", None), make_ticket("1", "valid")]), [])

    def test_invalid_queries(self):
        queries = [None, "", "  \t\n", "<br><p></p>", 42]
        self.assertEqual(clean_tickets([make_ticket(str(i), q) for i, q in enumerate(queries)]), [])

    def test_html_and_entities(self):
        result = clean_tickets([make_ticket("1", "VPN<br>reset &amp; <b>help</b>")])
        self.assertEqual(result[0]["query"], "VPN reset & help")

    def test_tokenization_and_negation(self):
        self.assertEqual(preprocess_text("I cannot connect to Wi-Fi_6!"), ["cannot", "connect", "wi", "fi", "6"])
        self.assertEqual(preprocess_text("the IS my and"), [])

    def test_optional_stemming(self):
        self.assertEqual(preprocess_text("days tickets", PorterStemmer()), ["day", "ticket"])

    def test_analysis_and_output(self):
        tickets = json.loads((DATA_DIR / "support_tickets.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "cleaned.json"
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                counts, top = analyze_tickets(clean_tickets(tickets), output_path=output)
            self.assertEqual(counts, {"IT": 3, "HR": 2, "Finance": 1})
            self.assertEqual(top, [("days", 2), ("vpn", 2), ("cannot", 1), ("company", 1), ("connect", 1)])
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(saved), 6)
            self.assertEqual(saved[0]["tokens"], ["reset", "vpn", "password", "urgent"])
            self.assertIn("Top 5 keywords", stream.getvalue())

    def test_empty_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "cleaned.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analyze_tickets([], output_path=output), ({}, []))
            self.assertEqual(json.loads(output.read_text()), [])


if __name__ == "__main__":
    unittest.main()
