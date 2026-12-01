import pandas as pd
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import warnings
import os
import logging
import re

# Disable SSL certificate verification warnings
from urllib3.exceptions import InsecureRequestWarning
warnings.simplefilter('ignore', InsecureRequestWarning)

# Configure logging to log both to a file and the console
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Remove any existing handlers
if logger.hasHandlers():
    logger.handlers.clear()

# File handler for logging to a file
file_handler = logging.FileHandler('scraping_final.log', encoding='utf-8')
file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)

# Stream handler for logging to the console
stream_handler = logging.StreamHandler()
stream_formatter = logging.Formatter('%(message)s')  # Simple format for console
stream_handler.setFormatter(stream_formatter)
logger.addHandler(stream_handler)

def sanitize_text(text):
    """
    Sanitizes the input text by removing any script tags, executable code, and potentially harmful content.
    """
    # Remove any script tags and their content
    text = re.sub(r'<script.*?>.*?</script>', '', text, flags=re.DOTALL | re.IGNORECASE)
    # Remove any inline event handlers (e.g., onclick, onmouseover)
    text = re.sub(r'on\w+=".*?"', '', text, flags=re.IGNORECASE)
    # Remove JavaScript URLs
    text = re.sub(r'javascript:', '', text, flags=re.IGNORECASE)
    # Remove any remaining angle brackets to prevent HTML tags
    text = text.replace('<', '&lt;').replace('>', '&gt;')
    # Remove any suspicious patterns (e.g., base64 encoded scripts)
    text = re.sub(r'data:text/.*?;base64,', '', text, flags=re.IGNORECASE)
    return text.strip()

def scrape_ads(url):
    """
    Scrapes ads from a given URL using Selenium and BeautifulSoup.

    :param url: The URL of the website to scrape.
    :return: A list of sanitized ad-related texts or URLs found on the page.
    """
    ads = []
    try:
        # Initialize Selenium WebDriver in headless mode
        chrome_options = Options()
        chrome_options.add_argument("--headless=new")  # Use the new headless mode
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-extensions")  # Disable any unnecessary extensions
        chrome_options.add_argument("--disable-gpu")  # Disable GPU hardware acceleration
        chrome_options.add_argument("--window-size=1280x1024")  # Set window size for headless mode
        chrome_options.add_argument('--ignore-certificate-errors')  # Ignore SSL certificate errors
        chrome_options.add_argument('--disable-blink-features=AutomationControlled')  # Prevent detection as bot
        chrome_options.add_argument('--disable-infobars')  # Disable infobars
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)

        # Initialize the Chrome driver with logs redirected to os.devnull to suppress them
        service = Service(
            ChromeDriverManager().install(),
            log_path=os.devnull  # Redirect ChromeDriver logs to null device
        )
        driver = webdriver.Chrome(service=service, options=chrome_options)

        # Set a page load timeout of 60 seconds
        driver.set_page_load_timeout(60)

        try:
            driver.get(url)
            # Wait for the body element to ensure the page has loaded
            WebDriverWait(driver, 60).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            time.sleep(5)  # Additional wait to allow JavaScript-heavy content to load
        except (WebDriverException, TimeoutException) as e:
            logger.error(f"URL {url} is not reachable or timed out. Error: {e}")
            driver.quit()
            return ads  # Return empty list if page load fails

        # Get the page content after JavaScript has executed
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        driver.quit()  # Close the browser

        # Remove <script> tags from the soup
        for script in soup.find_all('script'):
            script.decompose()

        # --- Scraping Elements Likely to Contain Ads ---

        # List of ad-related keywords
        ad_keywords = [
            'ad', 'ads', 'advertisement', 'sponsor', 'sponsored', 'promo',
            'banner', 'adunit', 'googlead', 'doubleclick', 'buy now', 'click here'
        ]

        # Expanded list of known ad-serving domains
        ad_domains = [
            'doubleclick.net', 'googleadservices.com', 'googlesyndication.com',
            'adservice.google.com', 'adservice.google.co.in', 'ad.doubleclick.net',
            'pagead2.googlesyndication.com', 'adclick.g.doubleclick.net',
            'ads.yahoo.com', 'ads.bing.com', 'adnxs.com', 'rubiconproject.com',
            'openx.net', 'pubmatic.com', 'criteo.com', 'advertising.com',
            'yieldmo.com', 'simpli.fi', 'smartadserver.com', 'amazon-adsystem.com',
            'media.net', 'taboola.com', 'outbrain.com', 'revcontent.com',
            'content.ad', 'mgid.com', 'adform.net', 'facebook.com',
            'moatads.com', 'adroll.com', 'appnexus.com', 'bidtellect.com',
            'casalemedia.com', 'contextweb.com', 'gumgum.com', 'lijit.com',
            'zedo.com', 'connexity.net', 'brightcove.com', 'criteo.net',
            'adsrvr.org', 'adsafeprotected.com', 'mathtag.com', 'quantserve.com',
            'scorecardresearch.com', 'teads.tv', 'triplelift.com', 'sharethrough.com',
            'spotxchange.com', 'spotx.tv', 'adblade.com', 'adzerk.net',
            'yieldlove.com', 'trustpilot.com', 'nativo.com', 'advertserve.com',
            'adtechus.com', 'emediate.eu', 'revcontent.com', 'powerad.ai',
            'adition.com', 'onetag.com', 'yandex.ru', 'baidu.com', 'sogou.com',
            '360.cn', 'msn.com', 'bing.com', 'adverline.com', 'adkernel.com',
            'adverticum.net', 'clickadu.com', 'hilltopads.com', 'propellerads.com',
            'popads.net', 'popcash.net', 'exoclick.com', 'adsterra.com',
            'trafficjunky.net', 'trafficfactory.biz', 'juicyads.com', 'ezoic.com'
        ]

        # Helper function to check if an element's attribute contains ad keywords
        def has_ad_keywords(attr_value):
            if not attr_value:
                return False
            if isinstance(attr_value, list):
                attr_value = ' '.join(attr_value)
            return any(keyword in attr_value.lower() for keyword in ad_keywords)

        # Helper function to check if a URL points to a known ad domain
        def is_ad_domain(url):
            if not url:
                return False
            return any(domain in url for domain in ad_domains)

        # --- Scrape <div> tags with ad-related class or id ---
        div_ads = soup.find_all('div', attrs={
            'class': has_ad_keywords,
            'id': has_ad_keywords
        })
        div_ad_texts = [div.get_text(separator=' ', strip=True) for div in div_ads if div.get_text(strip=True)]

        # --- Scrape <iframe> tags pointing to ad domains ---
        iframe_ads = [iframe for iframe in soup.find_all('iframe') if is_ad_domain(iframe.get('src', ''))]
        iframe_ad_texts = [iframe.get('src', '') for iframe in iframe_ads]

        # --- Scrape <img> tags pointing to ad domains ---
        img_ads = [img for img in soup.find_all('img') if is_ad_domain(img.get('src', ''))]
        img_ad_texts = [img.get('src', '') for img in img_ads]

        # --- Scrape <a> tags with ad-related class or id, or pointing to ad domains ---
        a_ads = [
            a for a in soup.find_all('a')
            if has_ad_keywords(a.get('class', '')) or has_ad_keywords(a.get('id', '')) or is_ad_domain(a.get('href', ''))
        ]
        a_ad_texts = [a.get('href', '') for a in a_ads if a.get('href', '')]

        # --- Scrape elements containing ad-related text ---
        text_ads = []
        for tag in ['span', 'p', 'aside', 'footer', 'section']:
            elements = soup.find_all(tag)
            for elem in elements:
                text = elem.get_text(separator=' ', strip=True)
                if any(keyword in text.lower() for keyword in ad_keywords):
                    text_ads.append(text)

        # --- Scrape <meta> tags with ad-related content ---
        meta_ads = [
            meta for meta in soup.find_all('meta')
            if any(
                has_ad_keywords(meta.get(attr, '')) for attr in ['name', 'content', 'property']
            )
        ]
        meta_ad_texts = [meta.get('content', '') for meta in meta_ads if meta.get('content', '')]

        # Combine all the ad texts found
        all_ads = (
            iframe_ad_texts + img_ad_texts + div_ad_texts +
            a_ad_texts + text_ads + meta_ad_texts
        )

        # Sanitize all extracted data
        sanitized_ads = [sanitize_text(ad) for ad in all_ads]

        # Filter out empty strings and duplicates
        sanitized_ads = list(set([ad for ad in sanitized_ads if ad]))

        return sanitized_ads

    except Exception as e:
        logger.error(f"Unexpected error while scraping {url}: {e}")
        return ads

def perform_scraping(input_csv, output_ads_csv):
    """
    Performs ad scraping on all URLs from the input CSV file.

    :param input_csv: Path to the input CSV file containing URLs.
    :param output_ads_csv: Path to the output CSV file to save scraped ads.
    """
    # Load URLs from the CSV file
    try:
        phish_data = pd.read_csv(input_csv)
        logger.info(f"Successfully read '{input_csv}'.")
    except FileNotFoundError:
        logger.error(f"Error: The file '{input_csv}' does not exist.")
        return
    except pd.errors.EmptyDataError:
        logger.error(f"Error: The file '{input_csv}' is empty.")
        return
    except pd.errors.ParserError:
        logger.error(f"Error: The file '{input_csv}' does not appear to be in CSV format.")
        return

    # Ensure the 'url' column exists (case-insensitive)
    url_column = None
    for col in phish_data.columns:
        if col.lower() == 'url':
            url_column = col
            break

    if not url_column:
        logger.error("Error: The CSV file must contain a 'url' column.")
        logger.error(f"Found columns: {phish_data.columns.tolist()}")
        return

    # Start scraping from the first row (index 0)
    start_row = 9401  # Adjusted to start from the first row
    all_urls = phish_data[url_column].iloc[start_row:].dropna().astype(str).str.strip().tolist()
    total_urls = len(all_urls)
    logger.info(f"Total URLs to scrape (from row {start_row+1} onward): {total_urls}")

    # Initialize a set to keep track of processed URLs
    processed_urls = set()

    # If output CSV exists, read it to get already processed URLs
    if os.path.exists(output_ads_csv):
        try:
            existing_ads = pd.read_csv(output_ads_csv)
            processed_urls = set(existing_ads['url'].dropna().astype(str).str.strip().unique().tolist())
            logger.info(f"Found {len(processed_urls)} already processed URLs in '{output_ads_csv}'.")
        except Exception as e:
            logger.error(f"Error reading '{output_ads_csv}': {e}")
            logger.error("Proceeding with scraping all URLs.")

    # Filter out URLs that have already been processed
    urls_to_scrape = [url for url in all_urls if url not in processed_urls]
    remaining_urls = len(urls_to_scrape)
    logger.info(f"Remaining URLs to scrape after excluding already processed ones: {remaining_urls}")

    if remaining_urls == 0:
        logger.info("All URLs have already been processed. Exiting.")
        return

    # Prepare the output CSV file
    if not os.path.exists(output_ads_csv):
        # Create the CSV with headers if it doesn't exist
        with open(output_ads_csv, 'w', encoding='utf-8') as f:
            f.write('url,ad\n')
        logger.info(f"Created new output file '{output_ads_csv}' with headers.")

    try:
        # Loop through each URL and scrape ads
        for idx, url in enumerate(urls_to_scrape, start=1):
            logger.info(f"Scraping ({idx}/{remaining_urls}): {url}")

            # Validate URL format
            if not (url.startswith('http://') or url.startswith('https://')):
                logger.warning(f"Invalid URL format. Skipping: {url}")
                continue

            # Disable SSL verification for requests.get to avoid SSL certificate errors
            try:
                # Use requests to check the URL's status with SSL verification turned off
                response = requests.get(url, verify=False, timeout=30)
                if response.status_code == 200:
                    ads = scrape_ads(url)
                    if ads:
                        # Create a DataFrame for the current URL's ads
                        current_ads_df = pd.DataFrame({'url': [url]*len(ads), 'ad': ads})

                        # Append to the output CSV using file handle to ensure immediate write
                        try:
                            with open(output_ads_csv, 'a', encoding='utf-8', newline='') as f:
                                current_ads_df.to_csv(f, header=False, index=False)
                            logger.info(f"Found {len(ads)} ads for {url}. Data appended to '{output_ads_csv}'.")
                        except Exception as e:
                            logger.error(f"Failed to append ads for {url} to '{output_ads_csv}': {e}")
                    else:
                        logger.info(f"No ads found for {url}.")
                else:
                    logger.warning(f"URL {url} is not reachable (status code {response.status_code}).")
            except requests.exceptions.SSLError as ssl_error:
                logger.error(f"SSL error while fetching {url}: {ssl_error}")
            except requests.exceptions.Timeout as timeout_error:
                logger.error(f"Request timed out while fetching {url}: {timeout_error}")
            except requests.exceptions.RequestException as e:
                logger.error(f"Error while fetching {url}: {e}")

            # Optional: Adding a small delay to prevent overwhelming the servers
            time.sleep(1)

    except KeyboardInterrupt:
        logger.info("Scraping interrupted by user (KeyboardInterrupt). Exiting gracefully.")
        print("\nScraping interrupted by user. Progress has been saved.")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")
        print(f"\nAn unexpected error occurred: {e}. Check the log file for more details.")

    logger.info(f"Scraping process terminated. Ads saved to '{output_ads_csv}'.")

def main():
    """
    Main function to execute the ad scraping process.
    """
    # Define input and output file paths
    input_csv = 'bad_urls_after_skip3.csv'       # Input CSV file with URLs
    output_ads_csv = 'scraped_ads_new_final.csv'  # Output CSV file for scraped ads

    # Perform ad scraping
    perform_scraping(input_csv=input_csv, output_ads_csv=output_ads_csv)

if __name__ == "__main__":
    main()
