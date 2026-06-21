import urllib.request
import os

# Assisted by Antigravity
def download_file(url, filename):
    if not os.path.exists('data/raw'):
        os.makedirs('data/raw')
    
    filepath = os.path.join('data/raw', filename)
    if not os.path.exists(filepath):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filepath)
        print("Download complete.")
    else:
        print(f"File {filename} already exists.")

if __name__ == "__main__":
    # URL for a public mirror of the kc_house_data.csv dataset
    dataset_url = "https://raw.githubusercontent.com/Shreyas3108/house-price-prediction/master/kc_house_data.csv"
    download_file(dataset_url, "kc_house_data.csv")
