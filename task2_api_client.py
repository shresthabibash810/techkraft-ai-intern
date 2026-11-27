"""Fetch a small set of public posts and return search-ready documents."""

import argparse
import json
import logging

import requests

API_URL = "https://jsonplaceholder.typicode.com/posts"
logger = logging.getLogger(__name__)


def format_post(post):
    """Turn an API post into the document format used by downstream code."""
    if not isinstance(post, dict):
        raise ValueError("Expected each post to be an object.")

    post_id = post["id"]
    title = post["title"]
    body = post["body"]
    if type(post_id) is not int or not isinstance(title, str) or not isinstance(body, str):
        raise ValueError("Post ID, title or body has an unexpected type.")

    return {
        "doc_id": post_id,
        "title": title.strip(),
        "content": body.replace("\n", " ").strip(),
        "word_count": len(body.split()),
    }


def fallback_documents():
    """Return two clearly labelled mock documents, not actual API posts."""
    mock_posts = [
        {"id": -1, "title": "Mock document: VPN help", "body": "This is sample content for offline testing.\nContact IT for real VPN guidance."},
        {"id": -2, "title": "Mock document: HR help", "body": "This is sample content for offline testing.\nContact HR for current company policies."},
    ]
    return [format_post(post) for post in mock_posts]


def fetch_posts(url=API_URL, timeout=10):
    """Fetch the first five posts, or use mock documents when fetching fails."""
    logger.info("Starting GET request to %s (timeout=%ss)", url, timeout)

    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        # raise_for_status handles 4xx and 5xx. The contract expects 200.
        if response.status_code != 200:
            raise requests.exceptions.HTTPError(f"Unexpected HTTP status {response.status_code}")

        posts = response.json()
        if not isinstance(posts, list) or len(posts) < 5:
            raise ValueError("Expected a JSON list containing at least five posts.")

        documents = [format_post(post) for post in posts[:5]]

    except requests.exceptions.Timeout as error:
        logger.error("Request timed out: %s", error)
    except requests.exceptions.ConnectionError as error:
        logger.error("Connection failed: %s", error)
    except requests.exceptions.HTTPError as error:
        logger.error("HTTP request failed: %s", error)
    except requests.exceptions.JSONDecodeError as error:
        logger.error("Response was not valid JSON: %s", error)
    except requests.exceptions.RequestException as error:
        logger.error("Request failed: %s", error)
    except (ValueError, KeyError, TypeError) as error:
        logger.error("Unexpected response data: %s", error)
    else:
        logger.info("Request succeeded; prepared %d documents.", len(documents))
        return documents

    # Keep the return structure the same, even when the API is unavailable.
    logger.warning("Using two mock fallback documents. They are not live API data.")
    return fallback_documents()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=API_URL, help="Override the endpoint to test error handling.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    print(json.dumps(fetch_posts(args.url), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
