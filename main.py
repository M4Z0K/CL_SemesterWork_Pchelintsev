## Инициализация и проверка GPU (аналог Ячейки 1)

import os
import sys
import shutil
import subprocess
from pathlib import Path

# Добавляем DLL-библиотеки CUDA из .venv в PATH для всех дочерних процессов (spacy train / evaluate)
site_pkgs = Path(sys.prefix) / "Lib" / "site-packages"
os.environ["PATH"] = f"{site_pkgs / 'torch' / 'lib'};{site_pkgs / 'nvidia' / 'cuda_runtime' / 'bin'};" + os.environ.get("PATH", "")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"

import torch
import spacy
from spacy import displacy
from spacy.tokens import Doc
import json


def run_cmd(cmd: list[str], cwd: str | None = None, check: bool = True):
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=check)


if torch.cuda.is_available():
    GPU_ID = 0
    print(f"[OK] Используется GPU: {torch.cuda.get_device_name(0)}")
else:
    GPU_ID = -1
    print("[ВНИМАНИЕ] GPU не найден, используется CPU")

GPU_ARGS = ["--gpu-id", str(GPU_ID)] if GPU_ID >= 0 else []


## Подготовка датасета NER (Ячейка 2)
os.makedirs("dataset", exist_ok=True)
run_cmd([sys.executable, "-m", "spacy", "convert", "./dataset/train.tsv", "./dataset", "-t", "json", "-n", "1", "-c", "iob"])
run_cmd([sys.executable, "-m", "spacy", "convert", "./dataset/test.tsv", "./dataset", "-t", "json", "-n", "1", "-c", "iob"])
run_cmd([sys.executable, "-m", "spacy", "convert", "./dataset/train.json", "./dataset", "-t", "spacy"])
run_cmd([sys.executable, "-m", "spacy", "convert", "./dataset/test.json", "./dataset", "-t", "spacy"])


## ЭТАП 1. Обучение и оценка модели NER (Ячейка 3)
run_cmd([sys.executable, "-m", "spacy", "init", "fill-config", "./base_config_rubert.cfg", "./config_rubert.cfg"])
run_cmd([sys.executable, "-m", "spacy", "debug", "data", "./config_rubert.cfg",
         "--paths.train", "./dataset/train.spacy", "--paths.dev", "./dataset/test.spacy"], check=False)
run_cmd([sys.executable, "-m", "spacy", "train", "./config_rubert.cfg",
         "--paths.train", "./dataset/train.spacy", "--paths.dev", "./dataset/test.spacy",
         "--output", "./ner_output", *GPU_ARGS])
run_cmd([sys.executable, "-m", "spacy", "evaluate", "./ner_output/model-best",
         "./dataset/test.spacy", *GPU_ARGS])


## ЭТАП 2. Подготовка датасета и обучение модели RE (Ячейка 4)
if not os.path.exists("./rel_component"):
    run_cmd([sys.executable, "-m", "spacy", "project", "clone", "tutorials/rel_component"])

os.makedirs("./rel_component/data", exist_ok=True)
os.makedirs("./rel_component/configs", exist_ok=True)
os.makedirs("./rel_component/scripts", exist_ok=True)

if os.path.exists("./rel_component_scripts"):
    shutil.copytree("./rel_component_scripts", "./rel_component/scripts", dirs_exist_ok=True)

shutil.copy("./rel_trf.cfg", "./rel_component/configs/rel_trf.cfg")
shutil.copy("./rel_tiny.cfg", "./rel_component/configs/rel_tiny.cfg")

# Патчим rel_model.py под Pydantic v2, чтобы nI и nO принимали None из конфига
rel_model_path = Path("./rel_component/scripts/rel_model.py")
code = rel_model_path.read_text(encoding="utf-8")
if "Optional[int]" not in code:
    if "from typing import" in code:
        code = code.replace("from typing import", "from typing import Optional,", 1)
    else:
        code = "from typing import Optional\n" + code
    code = code.replace("nI: int = None", "nI: Optional[int] = None")
    code = code.replace("nO: int = None", "nO: Optional[int] = None")
    rel_model_path.write_text(code, encoding="utf-8")
    print("[OK] rel_model.py успешно обновлён под Optional[int]!")

run_cmd([sys.executable, "./binary_converter.py", "./dataset/relations_train.json", "./rel_component/data/train.spacy"])
run_cmd([sys.executable, "./binary_converter.py", "./dataset/relations_test.json", "./rel_component/data/test.spacy"])
shutil.copy("./rel_component/data/test.spacy", "./rel_component/data/dev.spacy")

# Добавляем настройку сегментов памяти PyTorch для 8 ГБ VRAM
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Обучение и оценка основной RE-модели (rel_trf.cfg)
run_cmd([sys.executable, "-m", "spacy", "train", "configs/rel_trf.cfg",
         "--output", "training", "--paths.train", "data/train.spacy", "--paths.dev", "data/dev.spacy",
         "-c", "./scripts/custom_functions.py", *GPU_ARGS], cwd="./rel_component")
run_cmd([sys.executable, "./scripts/evaluate.py", "training/model-best", "data/test.spacy", "False"],
        cwd="./rel_component")

# Обучение и оценка облегчённой RE-модели (rel_tiny.cfg)
run_cmd([sys.executable, "-m", "spacy", "train", "configs/rel_tiny.cfg",
         "--output", "training_tiny", "--paths.train", "data/train.spacy", "--paths.dev", "data/dev.spacy",
         "-c", "./scripts/custom_functions.py", *GPU_ARGS], cwd="./rel_component")
run_cmd([sys.executable, "./scripts/evaluate.py", "training_tiny/model-best", "data/test.spacy", "False"],
        cwd="./rel_component")


## Тестирование объединённого пайплайна NER + RE (Ячейка 5)
if GPU_ID >= 0:
    spacy.prefer_gpu(GPU_ID)

rel_scripts = "./configs_and_scripts/rel_component_scripts" if os.path.exists("./configs_and_scripts/rel_component_scripts") else "./rel_component/scripts"
sys.path.insert(0, os.path.abspath(rel_scripts))

from rel_pipe import make_relation_extractor, score_relations
from rel_model import create_relation_model, create_classification_layer, create_instances, create_tensors

ner_path = "./ner_output/model-best"
rel_path = "./rel_component/training/model-best"
nlp_ner = spacy.load(ner_path)
nlp_rel = spacy.load(rel_path)

def _make_ru_tokenizer(nlp):
    from spacy.tokenizer import Tokenizer
    from spacy.util import compile_infix_regex
    infixes = list(nlp.Defaults.infixes) + [
        r"(?<=[А-Яа-яЁё])\.(?=\d)",
        r"(?<=\d)\.(?=[А-Яа-яЁё])",
    ]
    return Tokenizer(
        nlp.vocab,
        prefix_search=nlp.tokenizer.prefix_search,
        suffix_search=nlp.tokenizer.suffix_search,
        infix_finditer=compile_infix_regex(infixes).finditer,
        token_match=nlp.tokenizer.token_match,
    )

nlp_ner.tokenizer = _make_ru_tokenizer(nlp_ner)


def load_test(name: str) -> str:
    p = os.path.join("docs", name) if os.path.exists(os.path.join("docs", name)) else name
    with open(p, encoding="utf-8") as f:
        return f.read()


tests = [
    ("Тест 1 – Насос для транспортирования материалов (F04B)", load_test("doc01.txt")),
    ("Тест 2 – Устройство для подъема жидкости из скважин (F04B)", load_test("doc07.txt")),
    ("Тест 3 – Полезная модель для насосов высокого и сверхвысокого давления (F04B)", load_test("doc30.txt")),
]

os.makedirs("html_results", exist_ok=True)

for idx, (title, text) in enumerate(tests, start=1):
    doc_ner = nlp_ner(text)
    doc = Doc(nlp_rel.vocab, words=[t.text for t in doc_ner], spaces=[t.whitespace_ for t in doc_ner])
    doc.ents = [e for e in (doc.char_span(e.start_char, e.end_char, label=e.label_) for e in doc_ner.ents) if e is not None]

    for _, proc in nlp_rel.pipeline:
        doc = proc(doc)

    print(f"\n=== {title} ===")
    print([(e.text, e.label_) for e in doc.ents])

    ent_by_start = {e.start: e for e in doc.ents}
    for (s1, s2), rel_dict in doc._.rel.items():
        if s1 in ent_by_start and s2 in ent_by_start:
            best = max(rel_dict, key=rel_dict.get)
            if rel_dict[best] >= 0.2:
                print(f"  ({ent_by_start[s1].text!r}, {ent_by_start[s2].text!r}) --> {best} [{rel_dict[best]:.3f}]")

    html = displacy.render(doc_ner, style="ent", page=True)
    out_file = Path(f"html_results/test_{idx}.html")
    out_file.write_text(html, encoding="utf-8")
    print(f"HTML-визуализация сохранена: {out_file}")
