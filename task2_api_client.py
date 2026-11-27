
"""
Fetch a small set of public posts and return search ready documents.

This script retrieves sample posts from the JSONPlaceholder REST API
and converts the first five posts into a consistent document format.

It also handles network errors, unsuccessful HTTP responses, invalid
JSON and unexpected response data.

If the API is unavailable, two clearly labelled mock documents are
returned so that other parts of the application can continue working.
"""

# Allows users to provide command-line arguments.
import argparse

# Converts Python objects into JSON-formatted data.
import json

# Records useful messages about requests, errors and fallback behaviour.
import logging

# Used to send HTTP requests to the external API.
import requests


# Default API endpoint used to retrieve sample posts.
# JSONPlaceholder is a public testing API and does not require an API key.
API_URL = "https://jsonplaceholder.typicode.com/posts"


# Create a logger for this module.
# Using __name__ helps identify where log messages come from.
logger = logging.getLogger(__name__)


def format_post(post):
    """
    Convert a raw API post into a consistent document format.

    The original API response contains fields that may not be needed
    for further processing. This function keeps the required information,
    cleans the text and calculates the number of words in the content.

    Args:
        post: A dictionary containing the original API post.

    Returns:
        A dictionary containing doc_id, title, content and word_count.

    Raises:
        ValueError: If the post or its field types are invalid.
        KeyError: If a required field is missing.
    """

    # Each post should be a dictionary containing key-value pairs.
    # Reject other data types before trying to access their fields.
    if not isinstance(post, dict):
        raise ValueError("Expected each post to be an object.")

    # Extract the required fields from the original API response.
    post_id = post["id"]
    title = post["title"]
    body = post["body"]

    # Check that the ID is an integer and that both the title
    # and body contain strings.
    #
    # Using type(post_id) is not int also prevents Boolean values
    # such as True and False from being accepted as document IDs.
    if (
        type(post_id) is not int
        or not isinstance(title, str)
        or not isinstance(body, str)
    ):
        raise ValueError(
            "Post ID, title or body has an unexpected type."
        )

    # Return the post in a standard format that can be used
    # by other applications or future search systems.
    return {
        # Rename the original ID field to doc_id.
        "doc_id": post_id,

        # Remove unnecessary spaces from the beginning and end.
        "title": title.strip(),

        # Replace line breaks with spaces to make the content
        # easier to read and process.
        "content": body.replace("\n", " ").strip(),

        # Split the original body into words and count them.
        "word_count": len(body.split()),
    }


def fallback_documents():
    """
    Provide two sample documents when the external API is unavailable.

    These documents contain placeholder information for testing only.
    They are clearly labelled as mock documents so they are not
    confused with genuine API responses or actual company policies.

    Returns:
        A list containing two formatted mock documents.
    """

    # Use negative IDs to distinguish mock documents from
    # the positive IDs returned by JSONPlaceholder.
    mock_posts = [
        {
            "id": -1,
            "title": "Mock document: VPN help",
            "body": (
                "This is sample content for offline testing.\n"
                "Contact IT for real VPN guidance."
            ),
        },
        {
            "id": -2,
            "title": "Mock document: HR help",
            "body": (
                "This is sample content for offline testing.\n"
                "Contact HR for current company policies."
            ),
        },
    ]

    # Reuse format_post() instead of writing separate formatting logic.
    #
    # This ensures that both live API documents and fallback documents
    # have exactly the same structure.
    return [
        format_post(post)
        for post in mock_posts
    ]


def fetch_posts(url=API_URL, timeout=10):
    """
    Retrieve and format the first five posts from the external API.

    The function sends an HTTP GET request, checks the response status,
    validates the returned JSON and converts the first five posts
    into a consistent document format.

    If the request or response processing fails, the error is logged
    and two mock documents are returned instead.

    Args:
        url: The API endpoint. Defaults to JSONPlaceholder.
        timeout: The connection and read timeout in seconds.

    Returns:
        A list of five formatted API documents when successful,
        or two mock documents when a handled failure occurs.
    """

    # Record when the request starts, including the endpoint
    # and timeout being used.
    logger.info(
        "Starting GET request to %s (timeout=%ss)",
        url,
        timeout,
    )

    try:

        # Send a GET request to retrieve data from the API.
        #
        # The timeout prevents the program from waiting indefinitely
        # during connection or response-reading operations.
        response = requests.get(
            url,
            timeout=timeout,
        )

        # Raise an HTTPError if the server returns a client
        # or server error, such as 404 or 500.
        response.raise_for_status()

        # Some responses, such as HTTP 204, do not cause
        # raise_for_status() to raise an exception.
        #
        # Since this assignment expects HTTP 200 with actual
        # post data, explicitly reject any other status code.
        if response.status_code != 200:
            raise requests.exceptions.HTTPError(
                f"Unexpected HTTP status {response.status_code}"
            )

        # Convert the JSON response into Python data.
        # A successful HTTP request does not guarantee valid JSON.
        posts = response.json()

        # Make sure the API returns a list containing at least
        # five posts before attempting to process the records.
        if not isinstance(posts, list) or len(posts) < 5:
            raise ValueError(
                "Expected a JSON list containing at least five posts."
            )

        # Select only the first five posts using list slicing.
        #
        # Each selected post is passed through format_post()
        # to produce the required document structure.
        documents = [
            format_post(post)
            for post in posts[:5]
        ]

    except requests.exceptions.Timeout as error:

        # Handle situations where the connection or response
        # takes longer than the configured timeout.
        logger.error("Request timed out: %s", error)

    except requests.exceptions.ConnectionError as error:

        # Handle network connection problems, such as an
        # unavailable internet connection or unreachable server.
        logger.error("Connection failed: %s", error)

    except requests.exceptions.HTTPError as error:

        # Handle unsuccessful HTTP responses,
        # such as 404 Not Found or 500 Internal Server Error.
        logger.error("HTTP request failed: %s", error)

    except requests.exceptions.JSONDecodeError as error:

        # Handle responses that cannot be converted into valid JSON.
        # This may happen if the server returns plain text or HTML.
        logger.error("Response was not valid JSON: %s", error)

    except requests.exceptions.RequestException as error:

        # Handle other request-related problems that are not
        # covered by the more specific exceptions above.
        # An invalid URL is one possible example.
        logger.error("Request failed: %s", error)

    except (ValueError, KeyError, TypeError) as error:

        # Handle unexpected response structures, missing fields
        # or incorrect data types during document formatting.
        #
        # This protects the application even when the server
        # responds successfully but provides unusable data.
        logger.error("Unexpected response data: %s", error)

    else:

        # The else block runs only when the try block completes
        # without raising an exception.
        logger.info(
            "Request succeeded; prepared %d documents.",
            len(documents),
        )

        # Return the five successfully formatted API documents.
        return documents

    # This section is reached after one of the exceptions above
    # has been handled.
    #
    # Returning fallback documents allows the program to continue
    # without crashing and keeps the document structure consistent.
    #
    # The warning makes it clear that the returned documents
    # are mock data rather than genuine API results.
    logger.warning(
        "Using two mock fallback documents. They are not live API data."
    )

    return fallback_documents()


def main():
    """
    Run the API client from the terminal.

    This function reads command-line arguments, configures logging,
    calls the API client and displays the returned documents as JSON.

    Users can provide a different URL to demonstrate how the
    application handles unsuccessful or unexpected API responses.
    """

    # Create a command-line argument parser.
    # The module docstring is used as the program description.
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    # Allow the default API endpoint to be replaced through
    # the terminal without changing the Python source code.
    #
    # This is particularly useful when demonstrating error handling
    # with an invalid endpoint.
    parser.add_argument(
        "--url",
        default=API_URL,
        help="Override the endpoint to test error handling.",
    )

    # Read the arguments provided by the user.
    args = parser.parse_args()

    # Configure the logging format so each message includes
    # the date, time, severity level and description.
    #
    # INFO displays normal activity as well as warning
    # and error messages.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Retrieve documents using the selected API endpoint.
    documents = fetch_posts(args.url)

    # Convert the returned Python list into a readable JSON string.
    #
    # indent=2 makes the output easier to read.
    # ensure_ascii=False preserves non-English characters.
    print(
        json.dumps(
            documents,
            indent=2,
            ensure_ascii=False,
        )
    )


# Start the program only when this file is executed directly.
#
# When imported by another Python module or automated test,
# the individual functions can be used without running main().
if __name__ == "__main__":
    main()
