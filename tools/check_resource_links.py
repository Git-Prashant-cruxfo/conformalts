"""Check the resource links in the weekly guides and RESOURCES.md (needs internet access).

* YouTube links: asks YouTube's oEmbed endpoint for the video's title and channel, and tries to read the
  length from the watch page, so you can confirm each link opens the intended video.
* Other links: expects an HTTP success status (some publishers block scripts; open those by hand).

Usage:  python tools/check_resource_links.py
It only reads markdown files and prints a report; it never edits files.
"""

import json
import difflib
import pathlib
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[(?P<title>(?:[^\]\\]|\\.)+)\]\((?P<url>https?://[^)\s]+)\)")
YOUTUBE = re.compile(r"https://www\.youtube\.com/watch\?v=([\w-]{11})$")


def get(url, timeout=20):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (conformalts link check)"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8", "replace")


def _normalise_title(value):
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def youtube_info(url):
    _, body = get("https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(url, safe=""))
    info = json.loads(body)
    length = None
    try:
        _, page = get(url, timeout=12)
        match = re.search(r'"lengthSeconds":"(\d+)"', page)
        if match:
            seconds = int(match.group(1))
            length = f"{seconds // 60}:{seconds % 60:02d}"
    except (urllib.error.URLError, TimeoutError):
        pass
    return info.get("title", "?"), info.get("author_name", "?"), length or "?"


def main():
    failures = 0
    seen = set()
    sources = [ROOT / f"week{week}" / "README.md" for week in range(1, 5)] + [ROOT / "RESOURCES.md"]
    for path in sources:
        for match in LINK.finditer(path.read_text(encoding="utf-8")):
            title, url = match.group("title").replace("\\|", "|"), match.group("url")
            if url in seen:
                continue
            seen.add(url)
            try:
                if YOUTUBE.match(url):
                    found_title, channel, length = youtube_info(url)
                    expected, actual = _normalise_title(title), _normalise_title(found_title)
                    title_matches = expected in actual or actual in expected or difflib.SequenceMatcher(None, expected, actual).ratio() >= 0.80
                    status = "OK" if title_matches else "TITLE MISMATCH"
                    if not title_matches:
                        failures += 1
                    print(f"VIDEO  {status:>14}  {length:>6}  {found_title}  [{channel}]  <- listed as: {title}")
                else:
                    status, _ = get(url)
                    print(f"LINK   {status}  {url}")
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                failures += 1
                print(f"FAILED {url}: {error}")
    print(f"{failures} link(s) could not be checked automatically." if failures else "All links answered.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
