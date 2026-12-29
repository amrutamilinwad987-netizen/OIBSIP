import pandas as pd

apps = pd.DataFrame({
    "App": ["NotePad Lite", "FitPulse", "BudgetBuddy", "SnapQuiz"],
    "Category": ["Productivity", "Health", "Finance", "Games"],
    "Rating": [4.5, 4.2, 4.7, 3.9],
    "Installs": ["10,000+", "50,000+", "5,000+", "100,000+"],
    "Price": ["0", "$2.99", "0", "$0.99"],
})

reviews = pd.DataFrame({
    "App": ["NotePad Lite", "FitPulse", "BudgetBuddy", "SnapQuiz"],
    "Review": [
        "Fast and super helpful daily notes",
        "Good workouts but ads are annoying",
        "Best budget tracker I have used",
        "Fun game, crashes sometimes",
    ],
})

apps["Installs_num"] = (
    apps["Installs"].str.replace("+", "", regex=False).str.replace(",", "", regex=False).astype(int)
)
apps["Price_num"] = apps["Price"].str.replace("$", "", regex=False).astype(float)

pos_words = {"good", "great", "best", "helpful", "fun", "love"}
neg_words = {"bad", "annoying", "crashes", "slow", "worst"}

def simple_sentiment(text):
    words = set(text.lower().split())
    if words & pos_words:
        return "Positive"
    if words & neg_words:
        return "Negative"
    return "Neutral"

reviews["Sentiment"] = reviews["Review"].apply(simple_sentiment)
merged = apps.merge(reviews, on="App", how="left")

print(merged[["App", "Category", "Rating", "Installs_num", "Price_num", "Sentiment"]])
print("\nAverage rating by category:")
print(apps.groupby("Category")["Rating"].mean())
