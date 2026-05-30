# Project3
#Name:Mina Ayman Kamal
# Content-Based Recommendation System using:
# Pandas + NumPy + Scikit-learn + TF-IDF + Cosine Similarity

import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from collections import Counter


# =========================================================
# Color Helpers
# =========================================================

def color(text, code):
    return f"\033[{code}m{text}\033[0m"


GREEN = lambda t: color(t, "92")
RED = lambda t: color(t, "91")
CYAN = lambda t: color(t, "96")
YELLOW = lambda t: color(t, "93")
GRAY = lambda t: color(t, "90")
BOLD = lambda t: color(t, "1")


# =========================================================
# Load Dataset
# =========================================================

def load_dataset(path="raw_skills.csv"):

    try:
        df = pd.read_csv(path)

        required_columns = ["job_role", "skills"]

        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        return df

    except FileNotFoundError:
        print(RED("Dataset file not found."))
        exit()

    except Exception as e:
        print(RED(f"Error loading dataset: {e}"))
        exit()


# =========================================================
# Role Descriptions
# =========================================================

def get_role_descriptions():

    return {
        "Data Scientist":
            "Works on machine learning models and data analysis.",

        "Machine Learning Engineer":
            "Builds and deploys machine learning systems.",

        "DevOps Engineer":
            "Handles deployment, automation, and infrastructure.",

        "Cloud Architect":
            "Designs scalable cloud systems and services.",

        "Backend Developer":
            "Builds APIs, databases, and backend systems.",

        "Frontend Developer":
            "Creates user interfaces and web applications.",

        "Full Stack Developer":
            "Works on both frontend and backend systems.",

        "Cybersecurity Analyst":
            "Protects systems and networks from cyber attacks.",

        "AI Engineer":
            "Builds AI-powered applications and intelligent systems.",

        "Data Engineer":
            "Creates data pipelines and manages large datasets."
    }


# =========================================================
# Build Vocabulary
# =========================================================

def build_vocab(df):

    vocab = set()

    for skills in df["skills"]:
        for skill in skills.split():
            vocab.add(skill)

    return sorted(vocab)


# =========================================================
# Show Skill Categories
# =========================================================

def show_skill_categories(vocab):

    categories = {

        "Programming": [
            "Python", "Java", "C++", "JavaScript"
        ],

        "Data Science": [
            "SQL", "Pandas", "NumPy",
            "TensorFlow", "PyTorch"
        ],

        "Cloud & DevOps": [
            "AWS", "Azure", "Docker", "Kubernetes"
        ],

        "Web Development": [
            "React", "NodeJS", "HTML", "CSS"
        ],

        "AI Concepts": [
            "Machine_Learning",
            "Deep_Learning",
            "DevOps"
        ]
    }

    print(CYAN("\nSkill Categories:\n"))

    for category, skills in categories.items():

        available = [s for s in skills if s in vocab]

        if available:
            print(BOLD(category + ":"))
            print("  " + ", ".join(available))
            print()


# =========================================================
# Skill Frequency Analysis
# =========================================================

def skill_frequency_analysis(df):

    all_skills = []

    for skills in df["skills"]:
        all_skills.extend(skills.split())

    counter = Counter(all_skills)

    print(BOLD("\nMost Common Skills in Dataset:\n"))

    for skill, freq in counter.most_common(5):
        print(f"- {skill}: used in {freq} roles")


# =========================================================
# Match Strength Label
# =========================================================

def get_strength(score):

    pct = score * 100

    if pct >= 85:
        return "Excellent Match"

    elif pct >= 70:
        return "Strong Match"

    elif pct >= 50:
        return "Moderate Match"

    else:
        return "Weak Match"


# =========================================================
# Explain Recommendations
# =========================================================

def explain_match(matched):

    explanations = []

    if len(matched) >= 3:
        explanations.append(
            "You matched several important technical skills."
        )

    if "Python" in matched:
        explanations.append(
            "Python is highly valuable for this role."
        )

    if "Machine_Learning" in matched:
        explanations.append(
            "Your machine learning background improves compatibility."
        )

    return explanations


# =========================================================
# Get User Skills + Ratings
# =========================================================

def get_user_skills(vocab):

    print(CYAN("\nAvailable Skills:\n"))

    for i, skill in enumerate(vocab, start=1):
        print(f"{i}. {skill}")

    print()

    while True:

        raw = input(
            "Enter at least 3 skills (comma separated): "
        ).strip()

        skills = [
            s.strip().replace(" ", "_")
            for s in raw.split(",")
            if s.strip()
        ]

        lower_vocab = {
            v.lower(): v
            for v in vocab
        }

        valid = []
        invalid = []

        for skill in skills:

            key = skill.lower()

            if key in lower_vocab:
                valid.append(lower_vocab[key])

            else:
                invalid.append(skill)

        if invalid:
            print(GRAY(f"Ignored: {', '.join(invalid)}"))

        if len(valid) < 3:
            print(
                RED("Please enter at least 3 valid skills.\n")
            )
            continue

        # Skill Ratings
        ratings = {}

        print(CYAN("\nRate your skill level from 1 to 5:\n"))

        for skill in valid:

            while True:

                try:
                    rating = int(input(f"{skill}: "))

                    if 1 <= rating <= 5:
                        ratings[skill] = rating
                        break

                    else:
                        print("Enter a number between 1 and 5")

                except ValueError:
                    print("Please enter a valid number")

        return valid, ratings


# =========================================================
# Recommendation Engine
# =========================================================

def recommend_roles(df, user_skills, ratings):

    # Convert role skills into documents
    documents = df["skills"].tolist()

    # Create weighted user profile
    weighted_skills = []

    for skill in user_skills:

        weight = ratings.get(skill, 1)

        weighted_skills.extend([skill] * weight)

    user_document = " ".join(weighted_skills)

    documents.append(user_document)

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=None
    )

    tfidf_matrix = vectorizer.fit_transform(documents)

    # Separate vectors
    role_vectors = tfidf_matrix[:-1]
    user_vector = tfidf_matrix[-1]

    # Cosine similarity
    similarity_scores = cosine_similarity(
        user_vector,
        role_vectors
    )

    similarity_scores = np.array(
        similarity_scores
    ).flatten()

    # Normalize scores
    scaler = MinMaxScaler()

    normalized_scores = scaler.fit_transform(
        similarity_scores.reshape(-1, 1)
    ).flatten()

    # Create ranked dataframe
    ranked_df = df.copy()

    ranked_df["score"] = normalized_scores

    ranked_df = ranked_df.sort_values(
        by="score",
        ascending=False
    )

    return ranked_df


# =========================================================
# Display Results
# =========================================================

def display_results(results, user_skills, ratings):

    descriptions = get_role_descriptions()

    print(BOLD("\nTop Career Matches\n"))

    top_results = results.head(3)

    for i, (_, row) in enumerate(
        top_results.iterrows(),
        start=1
    ):

        title = row["job_role"]

        skills = row["skills"].split()

        matched = [
            s for s in user_skills
            if s in skills
        ]

        missing = [
            s for s in skills
            if s not in user_skills
        ][:4]

        score = row["score"] * 100

        print(f"{i}. {GREEN(title)}")

        print(f"   Match Score: {score:.2f}%")

        print(
            f"   Match Strength: "
            f"{YELLOW(get_strength(row['score']))}"
        )

        confidence = np.mean(results["score"]) * 100

        print(f"   System Confidence: {confidence:.2f}%")

        description = descriptions.get(
            title,
            "Technology role"
        )

        print(f"   Description: {description}")

        print(
            f"   Matched Skills: "
            f"{', '.join(matched)}"
        )

        print("   Skill Ratings:")

        for skill in matched:
            print(
                f"   - {skill}: "
                f"{ratings[skill]}/5"
            )

        if missing:

            print(
                f"   Recommended Skills To Learn: "
                f"{', '.join(missing)}"
            )

        explanations = explain_match(matched)

        if explanations:

            print("   Why this role matches:")

            for exp in explanations:
                print(f"   - {exp}")

        print()


# =========================================================
# Save Results
# =========================================================

def save_results(results):

    top_results = results.head(3)

    top_results.to_csv(
        "career_results.csv",
        index=False
    )

    print(
        GREEN(
            "\nResults saved to career_results.csv\n"
        )
    )


# =========================================================
# Main Program
# =========================================================

def main():

    print(BOLD("\nTech Stack Recommender\n"))

    # Load dataset
    df = load_dataset()

    # Build vocabulary
    vocab = build_vocab(df)

    print(f"{len(df)} job roles loaded.")
    print(f"{len(vocab)} unique skills found.")

    # Show categories
    show_skill_categories(vocab)

    # Show analysis
    skill_frequency_analysis(df)

    # User input
    user_skills, ratings = get_user_skills(vocab)

    # Generate recommendations
    ranked_results = recommend_roles(
        df,
        user_skills,
        ratings
    )

    # Display output
    display_results(
        ranked_results,
        user_skills,
        ratings
    )

    # Save output
    save_results(ranked_results)


# =========================================================
# Run Application
# =========================================================

if __name__ == "__main__":
    main()
