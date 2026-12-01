import pandas as pd
import requests
from io import StringIO

# OpenPhish API URL for phishing URLs in plain text format
openphish_url = 'https://openphish.com/feed.txt'  # Example API endpoint

# Fetch phishing data from the API
response = requests.get(openphish_url)

# Check if request was successful
if response.status_code == 200:
    # Convert the text response into a StringIO object (to behave like a file)
    phishing_csv = StringIO(response.text)
    
    # Load the phishing data into a Pandas DataFrame
    phish_data = pd.read_csv(phishing_csv, header=None, names=['url'])
    
    # Print the total number of phishing URLs retrieved
    print(f"Total phishing URLs retrieved: {len(phish_data)}")
    
    # Save the phishing URLs to a CSV file
    phish_data.to_csv('phishing_urls.csv', index=False)
    
    # Print confirmation message
    print("Phishing URLs have been saved to 'phishing_urls.csv'")
    
else:
    print(f"Failed to retrieve data. Status code: {response.status_code}")
