import json
import spacy
import sys

from pathlib import Path
from spacy.tokens import DocBin, Doc
from spacy.vocab import Vocab
from wasabi import Printer


import re
import spacy
from spacy.tokenizer import Tokenizer
from spacy.util import compile_infix_regex


def make_ru_tokenizer(nlp):
    """Токенизатор spaCy ru + правило: разбивать `буква.цифра` как три токена.
    Нужно для артефактов вида `участка.5`, `мембраны.1` и т.п."""
    infixes = list(nlp.Defaults.infixes) + [
        r"(?<=[А-Яа-яЁё])\.(?=\d)",     # участка.5 → участка | . | 5
        r"(?<=\d)\.(?=[А-Яа-яЁё])",     # 5.участка → 5 | . | участка
    ]
    return Tokenizer(
        nlp.vocab,
        prefix_search=nlp.tokenizer.prefix_search,
        suffix_search=nlp.tokenizer.suffix_search,
        infix_finditer=compile_infix_regex(infixes).finditer,
        token_match=nlp.tokenizer.token_match,
    )

nlp = spacy.blank("ru")
nlp.tokenizer = make_ru_tokenizer(nlp)

msg = Printer()

SYMM_LABELS = ["Binds"]
MAP_LABELS = {
    "PART-OF": "PART-OF",
    "LOCATED-AT": "LOCATED-AT",
    "CONNECTED-WITH": "CONNECTED-WITH",
    "IN-MANNER-OF": "IN-MANNER-OF",
    "ATTRIBUTE-FOR": "ATTRIBUTE-FOR",
}


def main(json_loc: Path, train_file: Path):
    """Creating the corpus from the Prodigy annotations."""
    Doc.set_extension("rel", default={},force=True)
    vocab = Vocab()

    docs = {"train": [], "dev": [], "test": [], "total": []}
    ids = {"train": set(), "dev": set(), "test": set(), "total":set()}
    count_all = {"train": 0, "dev": 0, "test": 0,"total": 0}
    count_pos = {"train": 0, "dev": 0, "test": 0,"total": 0}

    with open(json_loc, encoding="utf-8") as jsonfile:
        file = json.load(jsonfile)
        for example in file:
            span_starts = set()
            neg = 0
            pos = 0

            # Parse the tokens
            tokens=nlp(example["document"])    

            spaces=[]
            spaces = [True if tok.whitespace_ else False for tok in tokens]
            words = [t.text for t in tokens]
            doc = Doc(nlp.vocab, words=words, spaces=spaces)

            # Parse the GGP entities
            spans = example["tokens"]
            entities = []
            span_end_to_start = {}
            for span in spans:
                entity = doc.char_span(
                     span["start"], span["end"], label=span["entityLabel"]
                 )

                span_end_to_start[span["token_start"]] = span["token_start"]
                entities.append(entity)
                span_starts.add(span["token_start"])

            doc.ents = entities

            # Parse the relations
            rels = {}
            for x1 in span_starts:
                for x2 in span_starts:
                    rels[(x1, x2)] = {}

            relations = example["relations"]
            for relation in relations:
                # the 'head' and 'child' annotations refer to the end token in the span
                # but we want the first token
                start = span_end_to_start[relation["head"]]
                end = span_end_to_start[relation["child"]]
                label = relation["relationLabel"]

                #label = MAP_LABELS[label]
                if label not in rels[(start, end)]:
                    rels[(start, end)][label] = 1.0
                    pos += 1

            # The annotation is complete, so fill in zero's where the data is missing
            for x1 in span_starts:
                for x2 in span_starts:
                    for label in MAP_LABELS.values():
                        if label not in rels[(x1, x2)]:
                            neg += 1
                            rels[(x1, x2)][label] = 0.0

            doc._.rel = rels

            # only keeping documents with at least 1 positive case
            if pos > 0:
                    docs["total"].append(doc)
                    count_pos["total"] += pos
                    count_all["total"] += pos + neg


    docbin = DocBin(docs=docs["total"], store_user_data=True)
    docbin.to_disk(train_file)
    msg.info(
        f"{len(docs['total'])} training sentences"
    )

if __name__ == "__main__":
    """
    Convertor JSON to spacy binary format.

    Example: python binary_converter.py ./relations_train.json ./relations_train.spacy
    """
    if len(sys.argv) < 3:
        print("Warning! The input (.json) and output (.spacy) pathes are expected.")
        exit(0)

    annotation = sys.argv[1]
    train_file = sys.argv[2]  

    main(annotation, train_file)
