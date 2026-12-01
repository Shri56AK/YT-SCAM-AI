import requests

YOUTUBE_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"

def fetch_video_comments(video_id, api_key, max_results=50):
    """Fetch public top-level comments using the YouTube Data API v3."""
    if not api_key:
        raise ValueError("Provide a YouTube Data API key.")
    params = {
        "part": "snippet", "videoId": video_id, "key": api_key,
        "maxResults": min(max(int(max_results), 1), 100),
        "textFormat": "plainText",
    }
    response = requests.get(YOUTUBE_COMMENTS_URL, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    rows = []
    for item in payload.get("items", []):
        snippet = item["snippet"]["topLevelComment"]["snippet"]
        rows.append({
            "author": snippet.get("authorDisplayName", ""),
            "content": snippet.get("textDisplay", ""),
            "published_at": snippet.get("publishedAt", ""),
            "like_count": snippet.get("likeCount", 0),
        })
    return rows
