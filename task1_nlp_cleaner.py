"""Clean helpdesk tickets and extract useful keywords for search."""

import argparse
import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "on", "in", "at", "of", "for", "and", "do", "does", "did", "i", "my",
    "to", "from", "or", "can", "could", "how", "what", "after", "with",
    "it", "its", "this", "that", "we", "our", "you", "your", "many", "get",
}


class TicketHTMLParser(HTMLParser):
    """Collect visible text without joining words separated by HTML tags."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        self.parts.append(" ")

    def handle_endtag(self, tag):
        self.parts.append(" ")


def remove_html(text):
    parser = TicketHTMLParser()
    parser.feed(text)
    parser.close()
    return " ".join("".join(parser.parts).split())


def clean_tickets(tickets):
    """Keep the first ticket for each ID and discard unusable queries."""
    seen_ids = set()
    cleaned = []

    for ticket in tickets:
        ticket_id = ticket["ticket_id"]
        if ticket_id in seen_ids:
            continue
        # Mark the ID before checking its query: the first occurrence wins.
        seen_ids.add(ticket_id)

        query = ticket.get("query")
        if not isinstance(query, str) or not query.strip():
            continue

        query = remove_html(query)
        if not query:
            continue

        # Copy the record so the original dataset stays unchanged.
        cleaned.append({**ticket, "query": query})

    return cleaned


def preprocess_text(text, stemmer=None):
    """Lowercase, tokenize and remove stop words; optionally stem words."""
    # Match letters and digits, not underscores or punctuation. A hyphen
    # separates two words rather than joining them (e.g. full-time).
    words = re.findall(r"[^\W_]+", text.lower())
    tokens = [word for word in words if word not in STOP_WORDS]

    # Negation is deliberately kept: 'cannot connect' is useful for support.
    if stemmer is not None:
        tokens = [stemmer.stem(word) for word in tokens]

    return tokens


def analyze_tickets(cleaned_tickets, stemmer=None, output_path=None):
    """Print summary statistics and save the records with their tokens."""
    if output_path is None:
        output_path = DATA_DIR / "cleaned_tickets.json"

    category_counts = Counter()
    keyword_counts = Counter()
    records = []

    for ticket in cleaned_tickets:
        tokens = preprocess_text(ticket["query"], stemmer)
        category_counts[ticket["category"]] += 1
        keyword_counts.update(tokens)
        records.append({**ticket, "tokens": tokens})

    # Sort tied counts alphabetically so the output is predictable.
    top_keywords = sorted(keyword_counts.items(), key=lambda item: (-item[1], item[0]))[:5]

    print(f"Valid tickets: {len(records)}")
    print("Tickets by category:")
    for category, count in sorted(category_counts.items()):
        print(f"  {category}: {count}")
    print("Top 5 keywords:")
    for word, count in top_keywords:
        print(f"  {word}: {count}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(f"Saved cleaned tickets to {output_path}")

    return dict(category_counts), top_keywords


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", action="store_true", help="Apply Porter stemming (optional bonus).")
    parser.add_argument("--input", type=Path, default=DATA_DIR / "support_tickets.json")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "cleaned_tickets.json")
    args = parser.parse_args()

    stemmer = None
    if args.stem:
        # PorterStemmer works without downloading any NLTK datasets.
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()

    with args.input.open(encoding="utf-8") as file:
        tickets = json.load(file)

    print(f"Original tickets: {len(tickets)}")
    cleaned = clean_tickets(tickets)
    print(f"Removed tickets: {len(tickets) - len(cleaned)}")
    analyze_tickets(cleaned, stemmer=stemmer, output_path=args.output)


if __name__ == "__main__":
    main()
