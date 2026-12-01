import pandas as pd
import re
import numpy as np

# Step 1: Load the English text ads from the CSV file
ads_df = pd.read_csv('english_text_ads.csv')  # Contains 'ad' column

# Ensure that the 'ad' column is present
if 'text_ad' not in ads_df.columns:
    raise ValueError("The input CSV file must contain an 'ad' column.")

# Display initial count
initial_count = len(ads_df)
print(f"Total English text ads loaded: {initial_count}\n")

# Step 2: Label the ads into categories using the scoring mechanism
def label_ads(ad_text):
    if not isinstance(ad_text, str):
        return 'other'  # Label as 'other' for invalid entries

    # Define keyword lists for categorization

    # Expanded mal-advertising keywords
    maladvertising_keywords = [
        "deal", "no down payment", "window", "urgent response needed", "unusual activity", 
    "award-winning", "drawings", "earn per week", "get rich", "offers", "low cost", 
    "male enhancement", "offer", "new customers only", "compensation", "winter", 
    "risk-free", "limited offer", "secret formula", "lottery", "viagra", "secret", 
    "hidden charges", "update", "offered", "free download", "bitcoin", "earn per day", 
    "you've won", "limited time offer", "financial independence", "cancel anytime", 
    "click read", "online payday loan", "lose weight", "amazing", "join now", 
    "verify your account", "unbelievable", "get paid", "offering", "growing", 
    "click here", "work from home", "online pharmacy", "money", "click to claim", 
    "risk-free trial", "once in a lifetime", "don't delete", "log in", "inheritance", 
    "no experience needed", "urgent", "miracle supplement", "student loan forgiveness", 
    "apply instantly", "burn fat", "miracle", "100% free", "free access", "refinance now", 
    "ideal", "pre-approved", "hassle-free", "investment opportunity", "confirm", 
    "donation", "weight loss", "get cash now", "credit card required", "deals", 
    "security alert", "suspend", "make money", "medical breakthrough", "cheap meds", 
    "trial", "limited seats", "following", "guarantee", "pending transaction", 
    "pharmaceutical", "you have been selected", "download free", "lowest price", 
    "allowing", "eliminate debt", "urgent assistance needed", "windows", "click email", 
    "free dynamic", "click", "prize", "debt consolidation", "act immediately", 
    "risk free", "winner!", "eliminate bills", "unbelievable offer", "double your", 
    "get rich quick", "crypto", "shocking", "weight", "weight loss pills", "income", 
    "cheap flights", "no obligation", "no fees", "act now", "quick money", "offer expires", 
    "act fast", "personal loan", "bad credit ok", "special offers", "get slim", 
    "free dynamic dns", "lowest mortgage rates", "unclaimed funds", "increase traffic", 
    "instant", "blockchain", "exclusive", "bargain", "problem with your", "low interest rate", 
    "limited supply", "win", "winning", "special promotion", "banking alert", "easy money", 
    "access now", "meet singles", "replica", "reverse aging", "verify identity", 
    "trial offer", "winner", "adult dating", "final notice", "cialis", "claim", 
    "easy credit", "congratulations", "instant access", "luxury watch", "buy now", 
    "insurance offer", "no hidden fees", "earn cash", "loss", "claim your prize", 
    "zero risk", "freedom", "free trial", "instant approval", "guaranteed results", 
    "click email mail", "gift card", "lowest rate", "best price", "easy earnings", 
    "guaranteed", "financial freedom", "weight loss secrets", "free shipping", 
    "get out of debt", "clicking", "save big", "miracle cure", "earn money fast", 
    "limited time", "double your income", "meet local singles", "dear friend", "nigeria", 
    "wine", "no credit check", "discount", "unlock", "feel free", "as seen on tv", 
    "lottery winner", "don't miss", "create free", "online degree", "as seen on", 
    "exclusive deal", "no investment required", "urgent action required", "pharmacy", 
    "free", "clearance"
    ]

    # Expanded legitimate keywords
    legitimate_keywords = [
        "try service today", "deal", "industry certifications", "coming soon", "forum", "innovative", "subscribe to our newsletter", 
        "sales", "download", "terms service", "gift ideas", "get in touch", "limited stock", "login", "award-winning", 
        "norte shopping", "investors", "discount code", "media kit", "experience", "customer", "offer", "discover", "compliance", 
        "engage with us", "job openings", "buy", "features", "join us", "promo code", "SDK", "demo", "update", "corporate responsibility", 
        "press coverage", "subscribe today", "about us", "featured", "privacy", "download app", "get a quote", "secure checkout", 
        "home", "certified", "order today", "training program", "authentic", "register", "seminar", "money-back guarantee", 
        "optimization", "live chat", "read more", "customer support", "services", "faq", "download now", "trusted", "contact privacy", 
        "our story", "accessibility", "resources", "developers", "exclusive offer", "newsletter", "services setting", "gallery",
        "report an issue", "user agreement", "all rights reserved", "enterprise", "terms of service", "solution", "contact us", 
        "partners", "subscribe to newsletter", "user-friendly", "track order", "insights", "learn more", "contact information", 
        "product", "eco-friendly", "referral program", "e-books", "partner program", "join", "portfolio", "customers", "investor relations",
        "service today", "schedule", "service", "special", "news", "case studies", "API", "advisory board", "actions request services", 
        "high quality", "best seller", "reporting", "our clients", "become a member", "data protection", "events", "workshop", 
        "get updates", "guarantee", "view more", "catalog", "sale", "new", "membership", "blog post", "documentation","customer reviews", 
        "social media", "request demo", "products services", "satisfaction", "request a quote", "connect", "cookie policy", "subscribers", 
        "appointment", "customer success", "security", "legal", "contact support", "wholesale", "help", "conference", "solutions",
        "subscribe now", "official", "customer service", "data sheets", "newsroom", "contact sales", "privacy policy", "productivity", 
        "our mission", "get started", "sitemap", "customer testimonials", "site map", "press release", "follow us", "email support", 
        "certification", "open positions", "shop now", "request services", "privacy center", "account", "add to cart", "products",
        "strategic partners", "awards", "gift cards", "loyalty program", "shop", "view details", "find out more", "terms and conditions", 
        "mobile app", "request services setting", "terms", "benefits", "feedback", "support center", "mission statement", "brochures", 
        "training", "user guide", "knowledge base", "our team", "services setting privacy", "connect with us", "industry insights", 
        "limited edition", "subscribe newsletter", "support", "dns try service", "team", "performance", "support updates", "blog", "webinar", 
        "join our team", "unsubscribe", "analytics", "pricing", "stay informed", "awards and recognition", "email support updates",
        "sign in", "explore", "client list", "download brochure", "leadership", "apply now", "free shipping", "values", "integration", "sign up", 
        "meet the team", "product launch", "security center", "careers", "contact form", "find a store", "webinars", "case study", "learn about", 
        "discount", "upgrade", "customer portal", "affiliate program", "shopping", "order now", "how it works", "quality", "community", 
        "support updates url", "book now", "hostname email support", "try service", "testimonials", "dashboard", "whitepapers", "subscribe for updates", 
        "vision", "subscribe"
    ]

    # Expanded bypassed keywords
    bypassed_keywords = [
        "salvador norte shopping", "ad replacement", "added", "autoredirect", "financial fraud", 
    "download", "beacon", "redirect", "keylogger", "dark web", "ad policy", "ad markup", 
    "login", "advanced", "formjacking", "adchoices", "overlay ads", "malicious plugin", 
    "referrer spoofing", "token", "hidden ads", "port 80 redirects", "whitelisted", 
    "ad request", "county road", "cookie syncing", "clickjacking", "pixel tracking", 
    "adserve", "session replay", "click fraud", "XSS", "iphone ipad", "ip address hostname", 
    "browser fingerprinting", "address", "CSRF", "80 redirects", "download app", "jsonp", 
    "arise staff ready", "reveal", "device fingerprinting", "address long url", "optout", 
    "cyber attack", "real-time bidding", "address long", "ad id", "cryptojacking", 
    "command and control", "ad.click", "blocked content", "pubads", "fake update", "add cart", 
    "uses cookies", "strictly necessary cookies", "member advisory", "programmatic", "hidden", 
    "malvertising", "traditional", "cloaked", "contextual ads", "forced redirect", 
    "ip address long", "click id", "malicious payload", "onload", "adsense", "loadscript", 
    "ad reinsertion", "click through", "email address", "conversion", "utm_medium", "adblock", 
    "min read", "cdn", "ad server", "ad exchange", "DNS poisoning", "address hostname email", 
    "content delivery network", "utm_campaign", "evercookie", "ad measurement", "adware", 
    "trojan", "illegal content", "utm_source", "ad quality", "script injection", "javascript", 
    "ad", "behavioral targeting", "ad security", "action", "encoded payload", "cache busting", 
    "affiliate", "event", "doubleclick", "sponsored links", "data breach", "impression fraud", 
    "autoplay", "supercookie", "cookie", "interests relevant adverts", "click", "websocket", 
    "continue reading", "json", "header bidding", "ad tag", "drive-by download", "botnet", 
    "malicious extension", "advertising", "cookie policy", "demand-side platform", 
    "man-in-the-middle", "sessionid", "adserver", "distributed denial of service", "session", 
    "pixel", "el salvador", "impression id", "ga.js", "browser hijack", "tracking pixel", 
    "advertising partners used", "anonymizer", "credential harvesting", "VPN", "adverts sites", 
    "tracking", "adsblocked", "staff ready", "spyware", "ip addresses", "third-party", 
    "zombie cookie", "popunder", "made", "ransomware", "malware", "ad refresh", "post-roll", 
    "ad.doubleclick.net", "house ip address", "csa member advisory", "address hostname", 
    "iframe", "browser exploit", "obfuscated script", "sponsored content", "ad response", 
    "bypass", "web address", "referrer", "ad visibility", "interstitial", "proxy", 
    "zero-day exploit", "relevant adverts", "radio", "leading", "cookies active", "read", 
    "advertising partners", "ajax", "view through", "rootkit", "instagram", "webbug", 
    "cookies", "document.write", "fbq", "phishing", "data management platform", "tracking code", 
    "use cookies", "academy", "gtag.js", "cross-site", "MITM", "ad click", "dynamic ip address", 
    "malicious script", "retargeting", "pre-roll", "ad impression", "loading", "mid-roll", 
    "ad compliance", "domain spoofing", "ad network", "dynamic content", "logout", 
    "phishing attack", "identity theft", "ad script", "analytics", "hidden redirect", 
    "ad verification", "tracker", "admanager", "popup", "flash cookie", "DDoS", 
    "relevant adverts sites", "src=", "adwords", "ad fraud", "impression pixel", "brand safety", 
    "ads", "ad stacking", "bid shading", "ad injection", "read article", "ad stuffing", 
    "script src", "ad transparency", "ready help", "session hijack", "viewability", "exploit kit", 
    "unauthorized access", "upgrade", "exploits", "staff ready help", "api", "supply-side platform", 
    "necessary cookies", "enter email address", "google-analytics", "ad recovery", "tracking id", 
    "malicious code", "TOR", "cross-site scripting", "adservices", "native ads", "impression", 
    "load", "ip address", "C2 server", "HTML5 storage", "salvador norte", "adsystem"
    ]

    # Obfuscated ad patterns
    obfuscated_patterns = [
        r'[^\w\s]{5,}',  # Excessive special characters
        r'(?:\w+\d+|\d+\w+){3,}',  # Mix of letters and numbers repeated
        r'(?:[A-Za-z]\s){5,}',  # Single letters separated by spaces
        r'(?:[A-Z]{5,})',  # Long sequences of uppercase letters
        r'(?:\d{5,})',  # Long sequences of digits
        r'[A-Za-z0-9]{15,}',  # Long alphanumeric strings without spaces
        r'(?:\b\w{1}\b\s*){5,}',  # Single-character words repeated many times
        r'(?:\b\w{2}\b\s*){10,}',  # Two-character words repeated many times
        r'(?:.{0,2}\s*){30,}',  # Very short words or gibberish repeated many times
        r'[a-zA-Z]{4,}\d{4,}',  # Words followed by long digit sequences
        r'(?:\d+[a-zA-Z]+){3,}',  # Repeated digits and letters patterns
        r'[\w\d]{30,}',  # Very long word with letters and digits
        r'(.)\1{4,}',  # Repeated single character
        r'(?:[\u25A0-\u25FF]{3,})',  # Block characters or symbols repeated
        r'[\u0400-\u04FF]+',  # Cyrillic characters
        r'[\u0600-\u06FF]+',  # Arabic characters
        r'[\u4E00-\u9FFF]+',  # CJK characters
        r'[^\x00-\x7F]+',  # Non-ASCII characters
        r'(?:\b\w{1,2}\b\s*){15,}',  # Very short words repeated many times
        r'[\u0900-\u097F]+',  # Devanagari characters (e.g., Hindi)
        r'[\u0980-\u09FF]+',  # Bengali characters
        r'[\uAC00-\uD7AF]+',  # Hangul syllables (Korean)
        r'[\u3040-\u309F]+',  # Hiragana (Japanese)
        r'[\u30A0-\u30FF]+',  # Katakana (Japanese)
        r'\b(?:lorem|ipsum|dolor|sit|amet)\b',  # Common placeholder text
        r'(?:\b\w+\b\s*){50,}',  # Any words repeated excessively
    ]

    ad_text_lower = ad_text.lower()
    scores = {'bypassed': 0, 'mal-advertising': 0, 'legitimate': 0, 'obfuscated': 0}

    # Count keyword matches for each category
    for keyword in bypassed_keywords:
        if keyword in ad_text_lower:
            scores['bypassed'] += 1

    for keyword in maladvertising_keywords:
        if keyword in ad_text_lower:
            scores['mal-advertising'] += 1

    for keyword in legitimate_keywords:
        if keyword in ad_text_lower:
            scores['legitimate'] += 1

    # Count pattern matches for obfuscated ads
    for pattern in obfuscated_patterns:
        if re.search(pattern, ad_text_lower, re.IGNORECASE):
            scores['obfuscated'] += 1

    # Determine the category with the highest score
    max_score = max(scores.values())
    if max_score == 0:
        return 'other'
    else:
        # Get all categories with the highest score
        top_categories = [category for category, score in scores.items() if score == max_score]
        # Define priority in case of ties
        category_priority = ['bypassed', 'mal-advertising', 'legitimate', 'obfuscated']
        for category in category_priority:
            if category in top_categories:
                return category
        return top_categories[0]  # Fallback in case of unexpected scenario

# Apply the labeling function to the 'ad' column
ads_df['label'] = ads_df['text_ad'].apply(label_ads)

# Display count after initial labeling
label_counts_initial = ads_df['label'].value_counts()
print("Initial Labeling Results:")
print(label_counts_initial, "\n")

# Step 3: Process obfuscated ads separately
# Attempt to deobfuscate or further analyze obfuscated ads
def deobfuscate_text(text):
    # Example: Remove excessive special characters
    text = re.sub(r'[^\w\s]', '', text)
    # Remove words with 1-3 characters
    text = re.sub(r'\b\w{1,3}\b', '', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Extract ads where 'obfuscated' had the highest score
obfuscated_ads = ads_df[ads_df['label'] == 'obfuscated'].copy()

# Check if there are any obfuscated ads to process
if not obfuscated_ads.empty:
    # Deobfuscate the 'ad' text
    obfuscated_ads['deobfuscated_ad'] = obfuscated_ads['text_ad'].apply(deobfuscate_text)

    # Re-label the deobfuscated ads
    obfuscated_ads['new_label'] = obfuscated_ads['deobfuscated_ad'].apply(label_ads)

    # Update the labels in the main DataFrame
    ads_df.loc[obfuscated_ads.index, 'label'] = obfuscated_ads['new_label']

    # Display count after re-labeling obfuscated ads
    label_counts_after_obfuscation = ads_df['label'].value_counts()
    print("Labeling After Processing Obfuscated Ads:")
    print(label_counts_after_obfuscation, "\n")
else:
    print("No obfuscated ads found to process.\n")

# Step 4: Remove ads labeled as 'other' (i.e., not falling into any category)
initial_total_after_labeling = len(ads_df)
ads_df = ads_df[ads_df['label'] != 'other']
final_total = len(ads_df)
removed_other = initial_total_after_labeling - final_total
print(f"Total ads after removing 'other' category: {final_total} (Removed {removed_other})\n")

# Step 5: Prepare the output by enclosing ads in quotation marks
ads_df['ads'] = '"' + ads_df['text_ad'] + '"'

# Keep only the required columns
output_df = ads_df[['ads', 'label']]

# Step 6: Save the labeled dataset
output_df.to_csv('labeled_ads.csv', index=False)

print("Labeled ads saved to 'labeled_ads.csv'.\n")

# Step 7: Count the occurrences of each category
category_counts = ads_df['label'].value_counts()

# Print the count of ads in each category
print("Ads categorized by type:")
print(category_counts)

# Display total number of ads after cleaning and categorization
total_final_ads = len(ads_df)
print(f"\nTotal number of ads after cleaning and categorization: {total_final_ads}")
