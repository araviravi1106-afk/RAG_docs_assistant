
import os
import requests
import streamlit as st

from dotenv import load_dotenv

# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

SERPAPI_URL = "https://serpapi.com/search.json"


def get_secret(key):

    # First: Streamlit Secrets
    try:
        value = st.secrets.get(key)

        if value:
            return value

    except Exception:
        pass

    # Second: Environment variables
    return os.getenv(key)


SERPAPI_API_KEY = get_secret("SERPAPI_API_KEY")


# ==========================================
# IMAGE SEARCH FUNCTION
# ==========================================

def search_images(query, num_images=3):

    if not query or not query.strip():
        return []

    if not SERPAPI_API_KEY:

        print("SERPAPI_API_KEY is missing.")

        return []

    params = {
        "engine": "google_images",
        "q": query.strip(),
        "api_key": SERPAPI_API_KEY,
        "ijn": "0"
    }

    try:

        response = requests.get(
            SERPAPI_URL,
            params=params,
            timeout=(10, 30)
        )

        response.raise_for_status()

        data = response.json()

        # Check SerpAPI error
        if "error" in data:

            print("SerpAPI Error:", data["error"])

            return []

        image_results = data.get(
            "images_results",
            []
        )

        results = []

        seen_urls = set()

        for image in image_results:

            # Prefer thumbnail for frontend display
            image_url = (
                image.get("thumbnail")
                or image.get("original")
            )

            original_url = image.get(
                "original",
                ""
            )

            if not image_url:
                continue

            # Avoid duplicate images
            if image_url in seen_urls:
                continue

            seen_urls.add(image_url)

            results.append({

                "image_url": image_url,

                "title": image.get(
                    "title",
                    "Relevant image"
                ),

                "source_url": image.get(
                    "link",
                    ""
                ),

                "original_url": original_url,

                "source": image.get(
                    "source",
                    "Google Images"
                )

            })

            if len(results) >= num_images:
                break

        print(
            f"Image search completed: {len(results)} images found."
        )

        return results

    except requests.exceptions.Timeout:

        print("Image search request timed out.")

        return []

    except requests.exceptions.HTTPError as error:

        print(
            "SerpAPI HTTP Error:",
            error
        )

        return []

    except requests.exceptions.RequestException as error:

        print(
            "Image search API error:",
            error
        )

        return []

    except ValueError:

        print("Invalid JSON response from SerpAPI.")

        return []

    except Exception as error:

        print(
            "Unexpected image search error:",
            error
        )

        return []


# ==========================================
# IMAGE SEARCH TEST
# ==========================================

if __name__ == "__main__":

    query = input(
        "Enter image search query: "
    )

    images = search_images(
        query,
        num_images=5
    )

    if not images:

        print("No images found.")

    else:

        print(
            f"\nTotal images found: {len(images)}"
        )

        for index, image in enumerate(images, 1):

            print(f"\nIMAGE {index}")

            print(
                "Title:",
                image["title"]
            )

            print(
                "Image URL:",
                image["image_url"]
            )

            print(
                "Original URL:",
                image["original_url"]
            )

            print(
                "Source:",
                image["source_url"]
            )
