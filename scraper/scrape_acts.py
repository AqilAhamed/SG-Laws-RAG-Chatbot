"""
scraper/scrape_acts.py
Scrapes Singapore Statutes Online to collect all current Acts as JSON.

Usage:
    python scraper/scrape_acts.py                # scrape all ~523 acts
    python scraper/scrape_acts.py --limit 10     # quick test (10 acts)
    python scraper/scrape_acts.py --letter C     # only C-letter acts
"""
import os, re, json, time, argparse
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://sso.agc.gov.sg"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "acts")
DELAY    = 1.5

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SG-Laws-RAG/1.0; educational)",
    "Accept-Language": "en-US,en;q=0.9",
}

# Correct URL pattern discovered by inspection:
#   Page 1 (first):  /Browse/Act/Current/{letter}?PageSize=20&SortBy=Title&SortOrder=ASC
#   Page 2+:         /Browse/Act/Current/{letter}/{page_index}?PageSize=20&SortBy=Title&SortOrder=ASC
#   where page_index starts at 1 for the second page (0-indexed internally mapped as /1, /2, ...)
def browse_url(letter, page_index):
    qs = "?PageSize=20&SortBy=Title&SortOrder=ASC"
    if page_index == 0:
        return f"{BASE_URL}/Browse/Act/Current/{letter}{qs}"
    return f"{BASE_URL}/Browse/Act/Current/{letter}/{page_index}{qs}"


def get_soup(url, session, retries=3):
    for attempt in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=20)
            r.raise_for_status()
            return BeautifulSoup(r.text, "html.parser")
        except Exception as e:
            print(f"  [Retry {attempt+1}] {url} -- {e}")
            time.sleep(3)
    return None


def collect_act_links(letter, session):
    """
    Walk every browse page and collect unique (title, code) pairs.

    URL structure (confirmed against live site):
        Page 1:  /Browse/Act/Current/{letter}
        Page N:  /Browse/Act/Current/{letter}/{N-1}   (N-1 in path, 0-indexed)
    Stop when a page returns no new act links.
    """
    acts = []
    seen = set()
    page_index = 0

    while True:
        url  = browse_url(letter, page_index)
        print(f"  [Browse] Fetching page {page_index + 1}: {url}")
        soup = get_soup(url, session)
        if soup is None:
            print(f"  [Browse] Failed to fetch — stopping.")
            break

        # Act links match /Act/UPPERCASE_CODE exactly (no trailing slash, no query)
        links = soup.find_all("a", href=re.compile(r"^/Act/[A-Z][A-Z0-9]+$"))
        new_acts = []
        for a in links:
            code  = a["href"].split("/Act/")[1]
            title = a.get_text(strip=True)
            if code and title and code not in seen:
                seen.add(code)
                new_acts.append({"title": title, "code": code})

        if not new_acts:
            print(f"  [Browse] Page {page_index + 1} returned no new acts — done paginating.")
            break

        acts.extend(new_acts)
        print(f"  [Browse] Page {page_index + 1}: +{len(new_acts)} acts  (total so far: {len(acts)})")

        time.sleep(DELAY)
        page_index += 1

    return acts


def scrape_act_text(code, title, session):
    """Fetch and clean the full text of a single Act page."""
    url  = f"{BASE_URL}/Act/{code}"
    soup = get_soup(url, session)
    if soup is None:
        return None

    for tag in soup(["script", "style", "nav", "header", "footer",
                     "noscript", "aside", "form", "input", "button"]):
        tag.decompose()

    body = (soup.find("div", id="legis-body")
            or soup.find("main")
            or soup.find("body"))
    if body is None:
        return None

    text = body.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return {
        "code":       code,
        "title":      title,
        "url":        url,
        "text":       text,
        "scraped_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }


def main():
    parser = argparse.ArgumentParser(description="Scrape Singapore Statutes Online")
    parser.add_argument("--limit",  type=int, default=None,
                        help="Max number of acts to scrape (default: all)")
    parser.add_argument("--letter", type=str, default="All",
                        help="Browse filter: All, A, B, C, ... (default: All)")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    session = requests.Session()

    print(f"[Scraper] Collecting full act list (letter={args.letter}) ...")
    acts = collect_act_links(args.letter, session)
    print(f"[Scraper] Total unique acts found: {len(acts)}")

    if args.limit:
        acts = acts[: args.limit]
        print(f"[Scraper] Limiting to first {args.limit} acts")

    scraped, skipped, failed = 0, 0, 0
    for i, act in enumerate(acts, 1):
        out_path = os.path.join(DATA_DIR, f"{act['code']}.json")
        if os.path.exists(out_path):
            print(f"  [{i}/{len(acts)}] SKIP {act['code']} (already saved)")
            skipped += 1
            continue

        print(f"  [{i}/{len(acts)}] Scraping: {act['title']} ({act['code']})")
        data = scrape_act_text(act["code"], act["title"], session)
        if data:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            scraped += 1
        else:
            print(f"  [FAIL] Could not scrape {act['code']}")
            failed += 1

        time.sleep(DELAY)

    print(f"\n[Scraper] Done. Scraped={scraped}  Skipped={skipped}  Failed={failed}")
    print(f"[Scraper] Acts saved to: {os.path.abspath(DATA_DIR)}")
    print(f"[Scraper] Next step:  python app/ingest.py")


if __name__ == "__main__":
    main()
