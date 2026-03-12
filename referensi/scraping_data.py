# %% [markdown]
# # Import
# %%
from google_play_scraper import reviews, Sort
from tqdm import tqdm
import pandas as pd
import time
import csv
# %% [markdown]
# # Scraping data
# %%
def get_reviews(app_id, lang='id', country='id', target_review=30000, jumlah_per_bagian=100):
    """
    Fungsi untuk mengambil review aplikasi dari Google Play Store dengan progress bar.
    
    Parameters:
    - app_id (str)           : ID aplikasi di Google Play Store.
    - lang (str)             : Bahasa review. Contoh: 'id' untuk Bahasa Indonesia.
    - country (str)          : Negara asal review. Contoh: 'id' untuk Indonesia.
    - target_review (int)    : Jumlah total review yang ingin diambil.
    - jumlah_per_bagian (int): Jumlah review yang diambil per batch.
    
    Returns:
    - DataFrame yang berisi semua review yang diambil.
    """

    all_reviews = []

    with tqdm(total=target_review, desc="Get all reviews: ") as progress_bar:
        for _ in range(0, target_review, jumlah_per_bagian):
            try:
                # Mengambil review dalam batch
                hasil, _ = reviews(
                    app_id,                
                    lang=lang,             
                    country=country,       
                    sort=Sort.MOST_RELEVANT,
                    count=jumlah_per_bagian 
                )
                
                # Menambahkan review ke list all_reviews
                all_reviews.extend(hasil)
                progress_bar.update(len(hasil))
                
                # Berhenti jika jumlah review yang diambil sudah memenuhi target
                if len(all_reviews) >= target_review:
                    break
                
            except Exception as e:
                print(f"Error: {e}")
                break

            time.sleep(1)

    # Mengubah list review menjadi DataFrame
    df_review = pd.DataFrame(all_reviews)
    return df_review

df_review = get_reviews('com.tokopedia.tkpd', target_review=30000, jumlah_per_bagian=100)
# %%
df_review.info()
# %%
df_review
# %% [markdown]
# # Save to CSV
# %%
with open('tokopedia_30k_reviews.csv', mode='w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    writer.writerow(['Review'])
    
    # Loop melalui setiap ulasan dalam DataFrame
    for index, row in df_review.iterrows():
        writer.writerow([row['content']])  # Menulis konten ulasan ke dalam file CSV
# %% [markdown]
# # Read data information
# %%
df_read_reviews = pd.read_csv('tokopedia_30k_reviews.csv', encoding='utf-8')

print(df_read_reviews)
# %%
!pipreqs --scan-notebooks