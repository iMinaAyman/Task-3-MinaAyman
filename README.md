# Tech Stack Recommender
### Project 3 — AI Recommendation Logic
**Name:** Mina Ayman Kamal

---

## Overview

A content-based career recommendation system that takes a user's skills and experience ratings, then returns the top 3 most relevant job roles using TF-IDF vectorization and cosine similarity scoring.

No user history or collaborative data is required — the system matches purely based on skill attributes.

---

## How It Works

The system follows a 4-step pipeline:

**1. Ingestion**
Reads `raw_skills.csv` and builds a shared vocabulary from all unique skills across every job role.

**2. Scoring**
Converts both the user profile and each job role into TF-IDF weighted vectors, then calculates cosine similarity between them.

```
cos(θ) = (A · B) / (||A|| × ||B||)
```

**3. Sorting**
Ranks all roles by similarity score in descending order.

**4. Filtering**
Returns only the Top 3 results to avoid choice overload. Results are saved to `career_results.csv`.

---

## Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Load and manage the dataset |
| `numpy` | Array operations and score normalization |
| `scikit-learn` | TF-IDF vectorization, cosine similarity, MinMax scaling |
| `collections` | Skill frequency analysis |

---

## Project Structure

```
project3/
│
├── recommender.py       # Main application
├── raw_skills.csv       # Dataset (job roles + skills)
├── career_results.csv   # Output file (generated on run)
└── README.md
```

---

## Setup & Usage

**1. Install dependencies**
```bash
pip install pandas numpy scikit-learn
```

**2. Make sure `raw_skills.csv` is in the same folder**

**3. Run the script**
```bash
python recommender.py
```

**4. Follow the prompts**
- Browse available skills by category
- Enter 3 or more skills (comma-separated)
- Rate each skill from 1 to 5
- View your top 3 career matches

---

## Dataset Format

`raw_skills.csv` must have exactly two columns:

```
job_role,skills
Data Scientist,Python SQL Machine_Learning Statistics Pandas
DevOps Engineer,AWS Docker Kubernetes CI/CD Linux
...
```

Skills are space-separated within the `skills` column. Multi-word skills use underscores (e.g. `Machine_Learning`).

---

## Output Example

```
Top Career Matches

1. Data Scientist
   Match Score: 91.40%
   Match Strength: Excellent Match
   Matched Skills: Python, SQL, Machine_Learning
   Skill Ratings:
   - Python: 5/5
   - SQL: 4/5
   Recommended Skills To Learn: Pandas, NumPy, TensorFlow
   Why this role matches:
   - You matched several important technical skills.
   - Python is highly valuable for this role.
```

Results are also saved automatically to `career_results.csv`.

---

## Key Concepts

**TF-IDF (Term Frequency – Inverse Document Frequency)**
Assigns higher weight to skills that are specific and rare across the dataset, and lower weight to generic skills that appear in many roles.

**Cosine Similarity**
Measures the angle between two vectors in skill-space. A score of 1.0 means perfect alignment; 0.0 means no overlap. This is magnitude-invariant, so the number of skills a role has doesn't unfairly skew results.

**Skill Ratings**
User ratings (1–5) are used to repeat each skill in the user profile document proportionally, giving higher-rated skills more influence in the TF-IDF weighting.

**Cold Start**
If no valid skills are entered, the user vector is all zeros and cosine similarity returns 0 for every role. The system prompts the user to re-enter valid skills before proceeding.

---

## Algorithm: Content-Based Filtering

This project uses **content-based filtering**, not collaborative filtering. That means:

- It does not need data from other users
- It does not need interaction history (clicks, purchases, ratings from others)
- It works immediately with only the item attributes (job role skills) and the user's own input

This makes it robust against the cold start problem on the item side, and practical to build without large datasets.
