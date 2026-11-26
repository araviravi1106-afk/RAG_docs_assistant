
import os
import requests

from dotenv import load_dotenv

load_dotenv()


# ==========================================
# CONFIGURATION
# ==========================================

SERPAPI_URL = "https://serpapi.com/search.json"

SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")


# ==========================================
# 1. SEARCH GOOGLE IMAGES
# ==========================================

def search_images(query, num_images=3):

    if not query or not query.strip():
        return []

    if not SERPAPI_API_KEY:
        print("SERPAPI_API_KEY is missing in .env")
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
            timeout=20
        )

        response.raise_for_status()

        data = response.json()

        image_results = data.get(
            "images_results",
            []
        )

        results = []

        for image in image_results:

            image_url = (
                image.get("thumbnail")
                or image.get("original")
            )

            if not image_url:
                continue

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

                "original_url": image.get(
                    "original",
                    ""
                ),

                "source": image.get(
                    "source",
                    "Google Images"
                )

            })

            if len(results) >= num_images:
                break

        return results

    except requests.exceptions.Timeout:

        print("Image search request timed out.")
        return []

    except requests.exceptions.RequestException as error:

        print("Image search API error:", error)
        return []

    except ValueError:

        print("Invalid JSON response from image search API.")
        return []

    except Exception as error:

        print("Unexpected image search error:", error)
        return []


# ==========================================
# 2. TEST IMAGE SEARCH
# ==========================================

if __name__ == "__main__":

    query = "Convolutional Neural Network architecture"

    images = search_images(
        query,
        num_images=3
    )

    if not images:

        print("No images found.")

    else:

        for index, image in enumerate(
            images,
            start=1
        ):

            print(f"\nImage {index}")

            print("Title:", image["title"])

            print("Image URL:", image["image_url"])

            print("Source:", image["source_url"])
