import nltk
import pandas as pd
from nltk.corpus import opinion_lexicon

df = pd.read_parquet("data/sst2/data/validation-00000-of-00001.parquet")

print(len(df), list(df.columns))

print(df.head())

nltk.data.path.append("data/nltk_data")

lexicon = set(opinion_lexicon.words())

print(len(lexicon), "charming" in lexicon, "movie" in lexicon)