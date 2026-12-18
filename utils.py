import re
import html
import json

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('stopwords')

EN_STOP = set(stopwords.words("english"))

def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def calculate_avg_rating(reviews):
    valid_ratings = [dic.get("rating") for dic in reviews
                     if dic.get("rating") is not None]
    if len(valid_ratings) == 0:
        return 0
    return sum(valid_ratings) / len(valid_ratings)

def calculate_total_helpful(reviews):
    valid_helpful = [dic.get("helpful_vote") for dic in reviews
                     if dic.get("helpful_vote") is not None]
    if len(valid_helpful) == 0:
        return 0
    return sum(valid_helpful)

def clean_text(text):
    '''
    restoring html entities
    [[ASIN:B00B7MTBWS Nesco RG-1400 Reversible Grill/Griddle] -> Nesco RG-1400 Reversible Grill/Griddle
    removing html tags, ______, ppx_yo2ov_dt_b_product_details, etc
    '''
    text = html.unescape(text)
    text = re.sub(r'\[\[ASIN:[A-Z0-9]+\s*(.*?)\]\]', r'\1', text)
    text = re.sub(r'\[\[.*?\]\]', ' ', text)
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'_{2,}', ' ', text)
    text = re.sub(r'\b\w*_\w*_\w*_\w*\b', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_review_list(reviews):
    review_list = [clean_text(dic.get("text")) for dic in reviews if dic.get("text")]
    return [t for t in review_list if t]

def preprocess_catalog(catalog_df):
    catalog_df["item_text"] = (catalog_df["title"] + " " + 
                        catalog_df["store"] + " " +
                        catalog_df["features"] + " " +
                        catalog_df["description"])

    catalog_df["item_text"] = catalog_df["item_text"].apply(clean_text)
    return catalog_df

def preprocess_queries(df):
    df["review_list"] = df["reviews"].apply(extract_review_list)
    df["combined_text"] = df["reviews"].apply(
        lambda x: " ".join([dic.get("text") for dic in x if dic.get("text")])
    )
    df["avg_rating"] = df["reviews"].apply(calculate_avg_rating)
    df["total_helpful"] = df["reviews"].apply(calculate_total_helpful)
    df["combined_text"] = df["combined_text"].apply(clean_text)
    return df

def nltk_tokenize(text: str):
    """Lowercase → tokenize → keep alphanumeric → remove stopwords."""
    toks = word_tokenize(text.lower())
    return [t for t in toks if any(c.isalnum() for c in t) and t not in EN_STOP]

