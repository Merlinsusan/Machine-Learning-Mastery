from mlxtend.frequent_patterns import fpgrowth
from mlxtend.preprocessing import TransactionEncoder
import pandas as pd

transactions = [
    ['milk', 'bread', 'eggs'],
    ['bread', 'butter'],
    ['milk', 'bread'],
    ['eggs', 'milk', 'bread', 'butter'],
    ['bread']
]

encoder = TransactionEncoder()
encoded = encoder.fit_transform(transactions)
df = pd.DataFrame(encoded, columns=encoder.columns_)

frequent_itemsets = fpgrowth(df, min_support=0.5, use_colnames=True)
print("Frequent Itemsets:")
print(frequent_itemsets)
