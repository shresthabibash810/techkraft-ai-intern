
"""
Clean helpdesk tickets and extract useful keywords for search.

This script prepares raw support ticket data for further text analysis.
It removes duplicate tickets, filters invalid queries, cleans HTML tags
and applies basic natural language processing (NLP).

It also generates category statistics, finds the five most frequent
keywords and saves the processed records in a separate JSON file.

Porter stemming is available as an optional feature to reduce words
to their common stems.
"""

# argparse allows users to pass options through the terminal.
import argparse

# json is used to read and write JSON data.
import json

# Regular expressions help extract words and remove punctuation.
import re

# Counter makes it easier to count categories and keyword frequencies.
from collections import Counter

# HTMLParser helps remove HTML tags while preserving readable text.
from html.parser import HTMLParser

# Path provides a convenient way to work with files and directories.
from pathlib import Path


# Locate the data folder relative to this Python script.
# This avoids using a fixed file path that only works on one computer.
DATA_DIR = Path(__file__).resolve().parent / "data"


# Common English words that usually provide little value
# when extracting keywords from support tickets.
#
# A set is used because checking whether a word exists in a set
# is generally faster than searching through a list.
#
# Negative words such as "not" and "cannot" are intentionally kept
# because they can change the meaning of a support request.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "on", "in", "at", "of", "for", "and", "do", "does", "did", "i", "my",
    "to", "from", "or", "can", "could", "how", "what", "after", "with",
    "it", "its", "this", "that", "we", "our", "you", "your", "many", "get",
}


class TicketHTMLParser(HTMLParser):
    """
    Extract text from queries that contain HTML formatting.

    This class extends Python's built-in HTMLParser to collect text
    while ignoring HTML tags.

    Spaces are added between text separated by tags to prevent
    separate words from accidentally joining together.
    """

    def __init__(self):
        """
        Initialize the HTML parser and prepare a list for extracted text.

        HTML character references such as &amp; are automatically
        converted into their readable characters.
        """

        # Initialize the built-in HTMLParser functionality.
        super().__init__(convert_charrefs=True)

        # Store the text fragments collected during parsing.
        self.parts = []

    def handle_data(self, data):
        """
        Collect the text found between HTML tags.

        This method is called automatically by HTMLParser
        whenever it encounters text in the input.
        """

        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        """
        Add a space whenever an opening HTML tag is found.

        For example, VPN<br>reset should become VPN reset,
        rather than VPNreset.
        """

        self.parts.append(" ")

    def handle_endtag(self, tag):
        """
        Add a space when a closing HTML tag is found.

        This helps preserve the separation between neighboring words.
        """

        self.parts.append(" ")


def remove_html(text):
    """
    Remove HTML tags and unnecessary whitespace from a query.

    The function uses TicketHTMLParser to extract text and then
    normalizes extra spaces, tabs and line breaks.

    Args:
        text: The original query containing text and possible HTML tags.

    Returns:
        A cleaned string without HTML tags or unnecessary whitespace.
    """

    # Create a new parser for the current query.
    parser = TicketHTMLParser()

    # Process the text and collect its readable content.
    parser.feed(text)

    # Finish processing any remaining parser input.
    parser.close()

    # Join the extracted text, split it by whitespace and join
    # it again using single spaces.
    #
    # This also removes leading and trailing whitespace.
    return " ".join("".join(parser.parts).split())


def clean_tickets(tickets):
    """
    Remove duplicate tickets and queries that contain no usable text.

    The first occurrence of each ticket ID is kept, provided its
    query is valid. Later records with the same ID are ignored.

    Queries containing None, empty strings, whitespace or non-string
    values are removed. HTML tags are also cleaned from valid queries.

    Args:
        tickets: A list of dictionaries containing support ticket data.

    Returns:
        A new list containing only valid and cleaned tickets.
    """

    # Keep track of ticket IDs that have already been encountered.
    seen_ids = set()

    # Store valid tickets after cleaning.
    cleaned = []

    # Process each ticket individually.
    for ticket in tickets:

        ticket_id = ticket["ticket_id"]

        # Skip the current ticket if its ID has already appeared.
        if ticket_id in seen_ids:
            continue

        # Remember the ID before validating its query.
        #
        # This follows the assignment's first-occurrence rule.
        # A later duplicate cannot replace an invalid first record.
        seen_ids.add(ticket_id)

        # Using get() returns None if the query field is missing,
        # instead of immediately raising a KeyError.
        query = ticket.get("query")

        # Reject null values, non-string values, empty strings
        # and queries containing only whitespace.
        if not isinstance(query, str) or not query.strip():
            continue

        # Remove HTML tags and normalize whitespace.
        query = remove_html(query)

        # A query may become empty after removing HTML.
        # For example, a query containing only <br> has no useful text.
        if not query:
            continue

        # Create a copy of the ticket and replace its query
        # with the cleaned version.
        #
        # This keeps the original dataset unchanged.
        cleaned.append({**ticket, "query": query})

    return cleaned


def preprocess_text(text, stemmer=None):
    """
    Convert cleaned text into useful NLP tokens.

    The preprocessing steps are:
        1. Convert the text to lowercase.
        2. Extract alphanumeric words using a regular expression.
        3. Remove punctuation and common English stop words.
        4. Apply stemming if a stemmer is provided.

    Args:
        text: The cleaned query that needs to be processed.
        stemmer: An optional stemming object, such as PorterStemmer.

    Returns:
        A list of processed word tokens.
    """

    # Convert the text to lowercase so that words such as
    # VPN, Vpn and vpn are treated as the same keyword.
    #
    # The regular expression extracts letters and numbers
    # while excluding punctuation and underscores.
    #
    # Hyphenated words are separated rather than joined.
    # For example, full-time becomes full and time.
    words = re.findall(r"[^\W_]+", text.lower())

    # Remove common stop words using list comprehension.
    #
    # Words such as "the", "is" and "my" are removed,
    # while negative words such as "cannot" are preserved.
    tokens = [
        word
        for word in words
        if word not in STOP_WORDS
    ]

    # Stemming is optional because it can reduce the readability
    # of individual keywords.
    #
    # For example, "days" becomes "day" and
    # "company" becomes "compani".
    if stemmer is not None:
        tokens = [
            stemmer.stem(word)
            for word in tokens
        ]

    return tokens


def analyze_tickets(cleaned_tickets, stemmer=None, output_path=None):
    """
    Analyze cleaned tickets and save the processed records.

    This function counts valid tickets by category, extracts the
    most frequent keywords and adds NLP tokens to each ticket.

    The results are displayed in the terminal and saved as JSON
    for further use in search or other data processing tasks.

    Args:
        cleaned_tickets: A list of valid tickets after data cleaning.
        stemmer: An optional stemming object.
        output_path: The location where the JSON file should be saved.

    Returns:
        A tuple containing:
            - A dictionary of ticket counts by category.
            - A list of the five most frequent keywords and their counts.
    """

    # Use the default output file when no custom path is provided.
    if output_path is None:
        output_path = DATA_DIR / "cleaned_tickets.json"

    # Count how many valid tickets belong to each department.
    category_counts = Counter()

    # Count how often each keyword appears across all valid queries.
    keyword_counts = Counter()

    # Store the final records along with their processed tokens.
    records = []

    for ticket in cleaned_tickets:

        # Convert the cleaned query into NLP tokens.
        tokens = preprocess_text(ticket["query"], stemmer)

        # Increase the count for the current ticket's category.
        category_counts[ticket["category"]] += 1

        # Add the current ticket's tokens to the keyword counter.
        # Repeated words are counted every time they appear.
        keyword_counts.update(tokens)

        # Preserve the existing ticket information and add
        # a new field containing the processed tokens.
        records.append({**ticket, "tokens": tokens})

    # Sort keywords by frequency from highest to lowest.
    #
    # item[1] represents the frequency, and the negative sign
    # places higher counts first.
    #
    # item[0] represents the keyword and is used to sort
    # alphabetically when two words have the same frequency.
    #
    # Slicing with [:5] keeps only the five highest-ranked keywords.
    top_keywords = sorted(
        keyword_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )[:5]

    # Display the total number of valid tickets.
    print(f"Valid tickets: {len(records)}")

    # Display ticket counts in alphabetical order by category.
    print("Tickets by category:")

    for category, count in sorted(category_counts.items()):
        print(f"  {category}: {count}")

    # Display the five most frequently occurring keywords.
    print("Top 5 keywords:")

    for word, count in top_keywords:
        print(f"  {word}: {count}")

    # Convert the output location into a Path object.
    output_path = Path(output_path)

    # Create the output directory if it does not already exist.
    # exist_ok=True prevents an error if the folder is already present.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the cleaned records and their NLP tokens to a JSON file.
    # The with statement automatically closes the file after writing.
    with output_path.open("w", encoding="utf-8") as file:

        # Indentation makes the JSON file easier to read.
        # ensure_ascii=False preserves non-English characters.
        json.dump(
            records,
            file,
            indent=2,
            ensure_ascii=False,
        )

        # Finish the JSON file with a newline.
        file.write("\n")

    # Display the location of the generated output file.
    print(f"Saved cleaned tickets to {output_path}")

    # Return the statistics so other functions and automated tests
    # can reuse them without reading the terminal output.
    return dict(category_counts), top_keywords


def main():
    """
    Run the complete ticket cleaning and NLP process.

    This function connects the different parts of the program.
    It reads command-line arguments, loads the original dataset,
    cleans the tickets, performs NLP analysis and saves the results.

    Users can also enable optional stemming or provide custom
    input and output file paths through the terminal.
    """

    # Create a command-line argument parser.
    # The module docstring is used as the program description.
    parser = argparse.ArgumentParser(description=__doc__)

    # Enable optional Porter stemming when --stem is supplied.
    # Without this argument, stemming remains disabled.
    parser.add_argument(
        "--stem",
        action="store_true",
        help="Apply Porter stemming (optional bonus).",
    )

    # Allow users to provide a different input JSON file.
    # The supplied support ticket dataset is used by default.
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "support_tickets.json",
    )

    # Allow users to choose where the processed JSON file is saved.
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "cleaned_tickets.json",
    )

    # Read the arguments provided by the user in the terminal.
    args = parser.parse_args()

    # Keep stemming disabled by default.
    stemmer = None

    # Only initialize PorterStemmer if the user requests stemming.
    if args.stem:

        # Import NLTK's stemmer only when it is needed.
        # PorterStemmer works without downloading additional
        # NLTK language datasets.
        from nltk.stem import PorterStemmer

        stemmer = PorterStemmer()

    # Load the original JSON dataset into a Python list.
    # UTF-8 encoding supports a wider range of text characters.
    with args.input.open(encoding="utf-8") as file:
        tickets = json.load(file)

    # Display the number of tickets before cleaning.
    print(f"Original tickets: {len(tickets)}")

    # Remove duplicates, invalid queries and HTML formatting.
    cleaned = clean_tickets(tickets)

    # Calculate how many records were removed during cleaning.
    print(f"Removed tickets: {len(tickets) - len(cleaned)}")

    # Perform NLP preprocessing, generate statistics
    # and save the final JSON output.
    analyze_tickets(
        cleaned,
        stemmer=stemmer,
        output_path=args.output,
    )


# Start the program only when this file is executed directly.
#
# If the file is imported by another Python module or a unit test,
# its functions can be used without automatically running main().
if __name__ == "__main__":
    main()
