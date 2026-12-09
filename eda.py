"""Basic exploratory checks from the original notebook."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("cleaned_churn.csv")

# These checks make the dataset easier to understand before encoding.
print(df.head())
print(df.columns)
print(df.describe(include="all"))
print("Duplicates:", df.duplicated().sum())
for column in ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]:
    print(f"\n{column}:\n", df[column].value_counts())

# A small chart is useful when this file is run directly.
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.tight_layout()
plt.savefig("churn_distribution.png")
plt.show()
