import streamlit as st
import pandas as pd
import numpy as np
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

import plotly.express as px

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Movie Recommendation Dashboard",
    page_icon="🎬",
    layout="wide"
)

# ==================================================
# LOAD DATA
# ==================================================

movies = pd.read_csv("movies.csv")

# ==================================================
# HANDLE MISSING VALUES
# ==================================================

text_cols = [
    "title",
    "description",
    "genre",
    "rating",
    "languages",
    "actors",
    "directors"
]

for col in text_cols:
    movies[col] = movies[col].fillna("")

movies["users_rating"] = movies["users_rating"].fillna(
    movies["users_rating"].mean()
)

movies["votes"] = movies["votes"].fillna(
    movies["votes"].median()
)

# ==================================================
# COMBINE TEXT
# ==================================================

movies["combined_text"] = (
    movies["title"] + " " +
    movies["description"] + " " +
    movies["genre"] + " " +
    movies["languages"] + " " +
    movies["rating"] + " " +
    movies["actors"] + " " +
    movies["directors"]
)

# ==================================================
# CLEAN TEXT
# ==================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

movies["combined_text"] = movies["combined_text"].apply(clean_text)

# ==================================================
# TF-IDF
# ==================================================

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(
    movies["combined_text"]
)

# ==================================================
# NORMALIZATION
# ==================================================

scaler = MinMaxScaler()

movies[
    ["users_rating_norm", "votes_norm"]
] = scaler.fit_transform(
    movies[["users_rating", "votes"]]
)

# ==================================================
# SIDEBAR OPTIONS
# ==================================================

genre_options = ["All"] + sorted(
    movies["genre"].dropna().unique().tolist()
)

language_options = ["All"] + sorted(
    movies["languages"].dropna().unique().tolist()
)

rating_options = ["All"] + sorted(
    movies["rating"]
    .fillna("")
    .replace("", "Unknown")
    .unique()
    .tolist()
)

# ==================================================
# RECOMMENDATION FUNCTION
# ==================================================

def recommend_movie(
    user_text,
    genre_filter,
    min_rating,
    language_filter,
    rating_filter,
    year_range,
    top_n
):

    # user tfidf
    user_vector = tfidf.transform([user_text])

    # cosine similarity
    similarity = cosine_similarity(
        tfidf_matrix,
        user_vector
    ).flatten()

    # final score
    final_score = (
        0.8 * similarity +
        0.15 * movies["users_rating_norm"] +
        0.05 * movies["votes_norm"]
    )

    # copy dataframe
    result = movies.copy()

    result["similarity_score"] = similarity
    result["final_score"] = final_score

    # genre filter
    if genre_filter != "All":

        result = result[
            result["genre"].str.contains(
                genre_filter,
                case=False,
                na=False
            )
        ]

    # minimum user rating
    result = result[
        result["users_rating"] >= min_rating
    ]

    # language filter
    if language_filter != "All":

        result = result[
            result["languages"].str.contains(
                language_filter,
                case=False,
                na=False
            )
        ]

    # movie classification rating filter
    if rating_filter != "All":

        if rating_filter == "Unknown":

            result = result[
                (result["rating"] == "") |
                (result["rating"].isna())
            ]

        else:

            result = result[
                result["rating"] == rating_filter
            ]

    # year filter
    result = result[
        (result["year"] >= year_range[0]) &
        (result["year"] <= year_range[1])
    ]

    # sorting
    result = result.sort_values(
        by="final_score",
        ascending=False
    ).head(top_n)

    return result

# ==================================================
# HEADER
# ==================================================

st.title("🎬 Indonesian Movie Recommendation System")

st.write(
    "Content-Based Recommendation using TF-IDF"
)

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.header("Movie Filter")

user_text = st.sidebar.text_input(
    "Search Movie or Keyword (Use english for better results)",
    "sad"
)

genre_filter = st.sidebar.selectbox(
    "Genre",
    genre_options
)

min_rating = st.sidebar.slider(
    "Minimum User Rating",
    0.0,
    10.0,
    6.0
)

language_filter = st.sidebar.selectbox(
    "Language",
    language_options
)

rating_filter = st.sidebar.selectbox(
    "Movie Classification Rating",
    rating_options
)

year_range = st.sidebar.slider(
    "Year Range",
    int(movies["year"].min()),
    int(movies["year"].max()),
    (
        int(movies["year"].min()),
        int(movies["year"].max())
    )
)

top_n = st.sidebar.slider(
    "Top N Recommendation",
    1,
    20,
    5
)

# ==================================================
# GET RECOMMENDATIONS
# ==================================================

recommendations = recommend_movie(
    user_text,
    genre_filter,
    min_rating,
    language_filter,
    rating_filter,
    year_range,
    top_n
)

# ==================================================
# TOP RECOMMENDATIONS
# ==================================================

st.subheader("🎥 Top Recommendations")

for _, row in recommendations.iterrows():

    st.markdown("---")

    st.markdown(f"## {row['title']}")

    st.write(f"Genre: {row['genre']}")
    st.write(f"Year: {row['year']}")
    st.write(f"Language: {row['languages']}")
    st.write(f"Movie Rating: {row['rating']}")
    st.write(f"User Rating: {row['users_rating']}")
    st.write(f"Runtime: {row['runtime']}")

    similarity_percent = row["similarity_score"] * 100

    st.write(
        f"Similarity Score: {similarity_percent:.2f}%"
    )

    st.progress(
        float(row["similarity_score"])
    )

# ==================================================
# LATEST MOVIES
# ==================================================

st.subheader("🆕 Latest Movies")

latest_movies = movies.sort_values(
    by="year",
    ascending=False
)[
    ["title", "year", "genre", "rating", "users_rating"]
].head(10)

st.dataframe(
    latest_movies,
    use_container_width=True
)

# ==================================================
# TOP 5 MOST LIKED MOVIES
# ==================================================

st.subheader("⭐ Top 5 Most Liked Movies")

filtered_movies = movies.copy()

if genre_filter != "All":

    filtered_movies = filtered_movies[
        filtered_movies["genre"].str.contains(
            genre_filter,
            case=False,
            na=False
        )
    ]

if language_filter != "All":

    filtered_movies = filtered_movies[
        filtered_movies["languages"].str.contains(
            language_filter,
            case=False,
            na=False
        )
    ]

filtered_movies = filtered_movies[
    filtered_movies["users_rating"] >= min_rating
]

filtered_movies = filtered_movies[
    (filtered_movies["year"] >= year_range[0]) &
    (filtered_movies["year"] <= year_range[1])
]

filtered_movies["weighted_score"] = (
    filtered_movies["users_rating"] *
    np.log1p(filtered_movies["votes"])
)

top_movies = filtered_movies.sort_values(
    by="weighted_score",
    ascending=False
).head(5)

fig = px.bar(
    top_movies,
    x="weighted_score",
    y="title",
    orientation="h",
    text="users_rating"
)

st.plotly_chart(
    fig,
    use_container_width=True
)