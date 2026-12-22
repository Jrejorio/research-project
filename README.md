# NLP Project

## Natural Language Processing and Large Language Models | Final Project

Authors : Grégory MAHÉ, Clovis JOHNSON

The goal of this project is to state if spelling mistakes or grammatical mistakes downgrade the sentiment classification (labelling a given sentence between "positive" or "negative").


# Downloads

SST-2 
```hf download stanfordnlp/sst2 data/validation-00000-of-00001.parquet --repo-type dataset --local-dir data/sst2```

lexicon:

```python -m nltk.downloader -d data/nltk_data opinion_lexicon```


# TODO
- [Cloclo] J'ai regardé le code de Greg et dans score.py, dans score_batch, il faudrait peut-être ajouter `logits_to_keep=1` comme argument car seule la position finale nous interesse pour la projection finale. Cela permet un gain de mémoire : pas besoin de stocker ce que le modèle a prédit pour toutes les autres positions autre que la dernière.
- [Cloclo] neither, none, hardly et barely ne sont pas protégés, alors qu'ils peuvent aussi inverser le sens et qu'ils apparaissent plusieurs fois au total. On pourrait les ajouter, mais cela changerait le protocole : à décider à deux et à noter dans ai_log.md.