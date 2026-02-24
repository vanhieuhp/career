import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import json
from datetime import datetime
from typing import List, Dict, Optional, Set
import time


class WebCrawler:
    """A flexible web crawler to extract content from websites."""

    def __init__(self, timeout: int = 10, delay: float = 1.0):
        """
        Initialize the crawler.

        Args:
            timeout: Request timeout in seconds
            delay: Delay between requests in seconds (be respectful)
        """
        self.timeout = timeout
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.visited_urls: Set[str] = set()

    def fetch_page(self, url: str) -> Optional[BeautifulSoup]:
        """Fetch and parse a single page."""
        try:
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            return BeautifulSoup(response.content, 'html.parser')
        except requests.RequestException as e:
            print(f"Error fetching {url}: {e}")
            return None

    def extract_text(self, soup: BeautifulSoup) -> str:
        """Extract all text content from a page."""
        for script in soup(["script", "style"]):
            script.decompose()
        return soup.get_text(separator='\n', strip=True)

    def extract_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract all links from a page."""
        links = []
        for link in soup.find_all('a', href=True):
            url = urljoin(base_url, link['href'])
            if self._is_valid_url(url, base_url):
                links.append(url)
        return links

    def extract_metadata(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract metadata from a page."""
        metadata = {
            'url': url,
            'title': soup.title.string if soup.title else 'No title',
            'timestamp': datetime.now().isoformat(),
            'description': '',
            'keywords': ''
        }

        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc:
            metadata['description'] = meta_desc.get('content', '')

        meta_keywords = soup.find('meta', attrs={'name': 'keywords'})
        if meta_keywords:
            metadata['keywords'] = meta_keywords.get('content', '')

        return metadata

    def extract_structured_data(self, soup: BeautifulSoup) -> Dict:
        """Extract structured data (headings, paragraphs, etc.)."""
        data = {
            'headings': [],
            'paragraphs': [],
            'images': [],
            'tables': []
        }

        # Extract headings
        for heading in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
            data['headings'].append({
                'level': heading.name,
                'text': heading.get_text(strip=True)
            })

        # Extract paragraphs
        for para in soup.find_all('p'):
            text = para.get_text(strip=True)
            if text:
                data['paragraphs'].append(text)

        # Extract images
        for img in soup.find_all('img'):
            data['images'].append({
                'src': img.get('src', ''),
                'alt': img.get('alt', '')
            })

        # Extract tables
        for table in soup.find_all('table'):
            rows = []
            for tr in table.find_all('tr'):
                cells = [td.get_text(strip=True) for td in tr.find_all(['td', 'th'])]
                if cells:
                    rows.append(cells)
            if rows:
                data['tables'].append(rows)

        return data

    def crawl_single_page(self, url: str, extract_structure: bool = True) -> Dict:
        """Crawl a single page and extract all content."""
        print(f"Crawling: {url}")

        soup = self.fetch_page(url)
        if not soup:
            return {}

        result = {
            'metadata': self.extract_metadata(soup, url),
            'text': self.extract_text(soup),
            'links': self.extract_links(soup, url)
        }

        if extract_structure:
            result['structured_data'] = self.extract_structured_data(soup)

        return result

    def crawl_recursive(self, start_url: str, max_pages: int = 10,
                       same_domain_only: bool = True) -> List[Dict]:
        """Recursively crawl multiple pages from a website."""
        results = []
        to_visit = [start_url]
        domain = urlparse(start_url).netloc

        while to_visit and len(results) < max_pages:
            url = to_visit.pop(0)

            if url in self.visited_urls:
                continue

            if same_domain_only and urlparse(url).netloc != domain:
                continue

            self.visited_urls.add(url)

            page_data = self.crawl_single_page(url)
            if page_data:
                results.append(page_data)

                # Add new links to visit queue
                for link in page_data.get('links', []):
                    if link not in self.visited_urls:
                        to_visit.append(link)

            time.sleep(self.delay)

        return results

    def save_to_json(self, data: Dict, filename: str) -> None:
        """Save crawled data to JSON file."""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Data saved to {filename}")

    def _is_valid_url(self, url: str, base_url: str) -> bool:
        """Check if URL is valid and should be crawled."""
        try:
            result = urlparse(url)
            return all([result.scheme in ['http', 'https'], result.netloc])
        except:
            return False


# Example usage
if __name__ == "__main__":
    # Single page crawl
    crawler = WebCrawler(delay=2.0)

    # Example: Crawl a single page
    url = "https://vnexpress.net/ai-va-cai-bay-nang-suat-5043292.html"
    result = crawler.crawl_single_page(url)

    if result:
        print("\n=== Page Metadata ===")
        print(json.dumps(result['metadata'], indent=2, ensure_ascii=False))

        print("\n=== Text Content (first 500 chars) ===")
        print(result['text'][:500])

        print("\n=== Found Links ===")
        for link in result['links'][:5]:
            print(f"  - {link}")

        # Save to file
        crawler.save_to_json(result, "crawled_data.json")

    # Recursive crawl (uncomment to use)
    # results = crawler.crawl_recursive(url, max_pages=5)
    # crawler.save_to_json(results, "crawled_pages.json")
