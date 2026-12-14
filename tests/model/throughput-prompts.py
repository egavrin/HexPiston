#!/usr/bin/env python3
"""Recreate fixed raw prompts in a new directory. Preserve every UTF-8 byte."""
import argparse
from pathlib import Path
import random
import subprocess

BASE = "8738cd4ce2faf0475d8ab71b2089c96e9e5ed5e9"
INTRO = (
    "Day 1, station 1. Most of the coast follows a low sandstone ridge. The surveyors walked east along the bay, past the inlet and a narrow stretch of sand, noting each place where a stream crossed the path. The reading was 11 centimeters, with a margin of 1 centimeters.\n"
    "Day 2, station 14. The maps were drawn at different scales, so the field team agreed on one reference point. They chose a stone bridge with a metal plate that the tide never reaches. The reading was 18 centimeters, with a margin of 2 centimeters.\n"
    "Day 3, station 10. Clear skies at dawn gave way to a low bank of clouds. An hour later the sun reappeared and the boat left the harbor with a crew of four and two sealed cases of instruments. The reading was 25 centimeters, with a margin of 3 centimeters.\n"
)
TASK = "\n\nSummarize the observations in three sentences."
PROMPTS = {
    "p77": "Day 1, station 1. Most of the coast follows a low sandstone ridge. The surveyors walked east along the bay, past the inlet and a narrow stretch of sand, noting each place where a stream crossed the path. The reading was 11 centimeters, one centimeter above the previous reading at noon.\n\nSummarize the observations in three sentences.",
    "val-bridge": "Write a polite two-sentence notice for cyclists. The old bridge is closed for repairs from 6 June until 15 June. A detour follows the canal.\n\nNotice to cyclists\n",
    "val-data": "The measured heights are 17, 21, 22, 18, 24 and 20 centimeters. Give the arithmetic mean and show how to compute it.\n\nThe mean is",
    "val-fruit": "List five fruits. For each one, give its name and a common color as a pair separated by a comma. Use a new line for each pair.\nApple, red\nBanana,",
    "val-grid": "# Convert indexes from a flat buffer to row and column in a 2D array.\ndef coordinates(index: int, width: int) -> tuple[int, int]:\n    if width <= 0:\n",
    "val-physics": "Why does a spoon placed in a glass of water look bent? Use a simple example of light crossing the boundary between air and water.\n\nWhen light",
    "val-ru": "Переведи на русский язык и сохрани обращение на «вы».\nIf you need more time to finish the assignment, please write to the course coordinator before Friday.\n\nПеревод:",
    "val-x": "Solve 4x - 7 = 21, then substitute the answer into the original equation to check it.\n\nStep 1.",
    "val-zh": "请写一段话，介绍在城市里骑自行车上班的优点和需要注意的问题。\n\n骑自行车上班",
    "mtest-32": "Can you write a short summary of a book about an astronomer who learns to build musical instruments? Use a calm tone and avoid the word “journey”.\n\nThe book",
    "mtest-cpp": "// C++17: merge two sorted lists of integers while removing all duplicates.\n#include <vector>\n#include <algorithm>\n\nstd::vector<int> merge_unique(const std::vector<int>& a, const std::vector<int>& b) {\n    ",
    "mtest-data": "Turn each line into a JSON object with the keys name, quantity and unit.\nflour, 250, g\nmilk, 120, ml\nsugar, 40, g\nsalt, 2, g\n\n[\n  {",
    "mtest-it": "Completa la frase e aggiungi un esempio concreto: \"Un buon modo per imparare una nuova lingua è\"\n\nUn buon modo per imparare una nuova lingua è",
    "mtest-pt": "Escreva um pequeno parágrafo sobre a importância das árvores nas cidades durante o verão.\n\nAs árvores",
    "mtest-rusum": "Сформулируй две основные мысли текста. По выходным в старом парке волонтёры проводят бесплатные занятия по рисованию. В дождливую погоду они встречаются в соседней библиотеке. Материалы выдают на месте.\n\n1.",
    "mtest-waves": "Explain in plain English why sound travels faster in water than in air. Use one simple comparison.\n\nSound travels",
    "mtest-zhcode": "请用 Python 编写一个函数判断传入的字符串是否为回文，并给出三个测试用例。\n\n下面是"
}


def library_log():
    """A second 3,340-token task that asks for analysis of synthetic data."""
    rng = random.Random(191223)
    branches = ("Речной", "Садовый", "Восточный", "Северный", "Маяк", "Парк")
    capacities = (60, 75, 90, 42, 56, 76)
    events = ("—",) * 5 + ("ремонт", "новые книги", "лекция", "мастерская", "клуб читателей",
                           "выставка", "экскурсия для школьников")
    text = """Городская библиотека за год открыла несколько новых залов. В таблице приведена часть условных данных за весну. Система учитывает входы через турникеты, отдельно фиксирует выдачу книг и вручную считает места, занятые в полдень. Если в зале проходила встреча, в журнале есть короткая отметка. В выходные библиотека работала шесть часов, в остальные дни десять. Повторный вход одного человека мог быть учтён несколько раз.

Дата,филиал,входы,выдано книг,мест занято,мест всего,событие
"""
    for i in range(121):
        day, branch = divmod(i, len(branches))
        event = rng.choice(events)
        visits = rng.randint(83, 292) + (43 if event not in ("—", "ремонт") else 0)
        books = rng.randint(21, 101)
        capacity = capacities[branch]
        seats = round(capacity * rng.uniform(0.34, 1.04))
        if event in ("лекция", "клуб читателей"):
            seats += 12
        text += f"{day + 1:02d}.03,{branches[branch]},{visits},{books},{min(seats, capacity)},{capacity},{event}\n"
    return text + """
Задание для аналитика. Подготовьте записку для директора библиотеки на русском языке. Найдите признаки нехватки мест и назовите два конкретных дня, которые стоит проверить в первую очередь. Объясните, почему число проходов через турникет само по себе не доказывает нехватку мест. Какие ещё данные нужно собирать перед изменением графика? Опирайтесь на журнал, укажите ограничения данных и предложите проверяемый эксперимент на следующий месяц.

Аналитическая записка

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    readme = subprocess.check_output(["git", "show", BASE + ":README.md"],
                                     cwd=Path(__file__).resolve().parent)
    prompts = dict(PROMPTS)
    prompts["p1224"] = INTRO + readme[:2443].decode() + "during this week." + TASK
    prompts["p3340"] = INTRO + readme[:9658].decode() + "." + TASK
    prompts["p3340-city"] = library_log()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, text in prompts.items():
        (args.out / (name + ".txt")).write_bytes(text.encode("utf-8"))


if __name__ == "__main__":
    main()
