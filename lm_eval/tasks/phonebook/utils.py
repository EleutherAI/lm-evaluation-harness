"""Utilities for the Phonebook Lookup long-context task.

The contexts are generated deterministically from a per-document seed, so the
task needs no external download: the dataset only carries (name, answer,
position, variant, seed, num_entries) and the full phonebook context is
materialized by ``load_dataset``.

Format follows the "Lost in the Middle" phonebook setup (Liu et al., 2023).
"""

import random

import datasets


FIRST_NAMES = [
    "James",
    "Mary",
    "John",
    "Patricia",
    "Robert",
    "Jennifer",
    "Michael",
    "Linda",
    "William",
    "Elizabeth",
    "David",
    "Barbara",
    "Richard",
    "Susan",
    "Joseph",
    "Jessica",
    "Thomas",
    "Sarah",
    "Charles",
    "Karen",
    "Christopher",
    "Nancy",
    "Daniel",
    "Lisa",
    "Matthew",
    "Betty",
    "Anthony",
    "Margaret",
    "Mark",
    "Sandra",
    "Donald",
    "Ashley",
    "Steven",
    "Kimberly",
    "Paul",
    "Emily",
    "Andrew",
    "Donna",
    "Joshua",
    "Michelle",
    "Kenneth",
    "Dorothy",
    "Kevin",
    "Carol",
    "Brian",
    "Amanda",
    "George",
    "Melissa",
    "Edward",
    "Deborah",
    "Ronald",
    "Stephanie",
    "Timothy",
    "Rebecca",
    "Jason",
    "Sharon",
    "Jeffrey",
    "Laura",
    "Ryan",
    "Cynthia",
    "Jacob",
    "Kathleen",
    "Gary",
    "Amy",
    "Nicholas",
    "Shirley",
    "Eric",
    "Angela",
    "Jonathan",
    "Helen",
    "Stephen",
    "Anna",
    "Larry",
    "Brenda",
    "Justin",
    "Pamela",
    "Scott",
    "Nicole",
    "Brandon",
    "Emma",
    "Benjamin",
    "Samantha",
    "Samuel",
    "Katherine",
    "Raymond",
    "Christine",
    "Gregory",
    "Debra",
    "Frank",
    "Rachel",
    "Alexander",
    "Catherine",
    "Patrick",
    "Carolyn",
    "Jack",
    "Janet",
    "Dennis",
    "Ruth",
    "Jerry",
    "Maria",
    "Tyler",
    "Heather",
    "Aaron",
    "Diane",
    "Jose",
    "Virginia",
    "Adam",
    "Julie",
    "Nathan",
    "Joyce",
    "Henry",
    "Victoria",
    "Douglas",
    "Olivia",
    "Zachary",
    "Kelly",
    "Peter",
    "Christina",
    "Kyle",
    "Lauren",
    "Walter",
    "Joan",
    "Ethan",
    "Evelyn",
    "Jeremy",
    "Judith",
    "Harold",
    "Megan",
    "Keith",
    "Cheryl",
    "Christian",
    "Andrea",
    "Roger",
    "Hannah",
    "Noah",
    "Martha",
    "Gerald",
    "Jacqueline",
    "Carl",
    "Frances",
    "Terry",
    "Gloria",
    "Sean",
    "Ann",
    "Austin",
    "Teresa",
    "Arthur",
    "Kathryn",
    "Lawrence",
    "Sara",
    "Jesse",
    "Janice",
    "Dylan",
    "Jean",
    "Bryan",
    "Alice",
    "Jordan",
    "Madison",
    "Billy",
    "Doris",
    "Bruce",
    "Abigail",
    "Gabriel",
    "Julia",
    "Logan",
    "Judy",
    "Albert",
    "Grace",
    "Willie",
    "Denise",
    "Alan",
    "Amber",
    "Juan",
    "Marilyn",
    "Wayne",
    "Beverly",
    "Elijah",
    "Danielle",
    "Randy",
    "Theresa",
    "Vincent",
    "Sophia",
    "Ralph",
    "Diana",
    "Roy",
    "Brittany",
    "Eugene",
    "Natalie",
    "Louis",
    "Isabella",
    "Russell",
    "Charlotte",
    "Bobby",
    "Rose",
    "Mason",
    "Alexis",
    "Philip",
    "Kayla",
    "Johnny",
    "Lori",
]
LAST_NAMES = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Gonzalez",
    "Wilson",
    "Anderson",
    "Thomas",
    "Taylor",
    "Moore",
    "Jackson",
    "Martin",
    "Lee",
    "Perez",
    "Thompson",
    "White",
    "Harris",
    "Sanchez",
    "Clark",
    "Ramirez",
    "Lewis",
    "Robinson",
    "Walker",
    "Young",
    "Allen",
    "King",
    "Wright",
    "Scott",
    "Torres",
    "Nguyen",
    "Hill",
    "Flores",
    "Green",
    "Adams",
    "Nelson",
    "Baker",
    "Hall",
    "Rivera",
    "Campbell",
    "Mitchell",
    "Carter",
    "Roberts",
    "Gomez",
    "Phillips",
    "Evans",
    "Turner",
    "Diaz",
    "Parker",
    "Cruz",
    "Edwards",
    "Collins",
    "Reyes",
    "Stewart",
    "Morris",
    "Morales",
    "Murphy",
    "Cook",
    "Rogers",
    "Gutierrez",
    "Ortiz",
    "Morgan",
    "Cooper",
    "Peterson",
    "Bailey",
    "Reed",
    "Kelly",
    "Howard",
    "Ramos",
    "Kim",
    "Cox",
    "Ward",
    "Richardson",
    "Watson",
    "Brooks",
    "Chavez",
    "Wood",
    "James",
    "Bennett",
    "Gray",
    "Mendoza",
    "Ruiz",
    "Hughes",
    "Price",
    "Alvarez",
    "Castillo",
    "Sanders",
    "Patel",
    "Myers",
    "Long",
    "Ross",
    "Foster",
    "Jimenez",
    "Powell",
    "Jenkins",
    "Perry",
    "Russell",
    "Sullivan",
    "Bell",
    "Coleman",
    "Butler",
    "Henderson",
    "Barnes",
    "Gonzales",
    "Fisher",
    "Vasquez",
    "Simmons",
    "Romero",
    "Jordan",
    "Patterson",
    "Alexander",
    "Hamilton",
    "Graham",
    "Reynolds",
    "Griffin",
    "Wallace",
    "Moreno",
    "West",
    "Cole",
    "Hayes",
    "Bryant",
    "Herrera",
    "Gibson",
    "Ellis",
    "Tran",
    "Medina",
    "Aguilar",
    "Stevens",
    "Murray",
    "Ford",
    "Castro",
    "Marshall",
    "Owens",
    "Harrison",
    "Fernandez",
    "Mcdonald",
    "Woods",
    "Washington",
    "Kennedy",
    "Wells",
    "Vargas",
    "Henry",
    "Chen",
    "Freeman",
    "Webb",
    "Tucker",
    "Guzman",
    "Burns",
    "Crawford",
    "Olson",
    "Simpson",
    "Porter",
    "Hunter",
    "Gordon",
    "Mendez",
    "Silva",
    "Shaw",
    "Snyder",
    "Mason",
    "Dixon",
    "Munoz",
    "Hunt",
    "Hicks",
    "Holmes",
    "Palmer",
    "Wagner",
    "Black",
    "Robertson",
    "Boyd",
    "Rose",
    "Stone",
    "Salazar",
    "Fox",
    "Warren",
    "Mills",
    "Meyer",
    "Rice",
    "Schmidt",
    "Garza",
    "Daniels",
    "Ferguson",
    "Nichols",
    "Stephens",
    "Soto",
    "Weaver",
    "Ryan",
    "Gardner",
    "Payne",
    "Grant",
    "Dunn",
    "Kelley",
    "Spencer",
    "Hawkins",
]

VARIANTS = {
    "1k": 50,
    "5k": 250,
    "10k": 500,
    "25k": 1250,
    "50k": 2500,
    "100k": 5000,
    "200k": 10000,
}
POSITIONS = ("beginning", "middle", "end")
NUM_DOCS_PER_POSITION = 30
_VARIANT_ORDER = list(VARIANTS)


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _phone_number(rng: random.Random) -> str:
    return f"{rng.randint(200, 999)}-{rng.randint(200, 999)}-{rng.randint(0, 9999):04d}"


def _target_index(num_entries: int, position: str) -> int:
    if position == "beginning":
        return 0
    if position == "end":
        return num_entries - 1
    return num_entries // 2


def _build_context(
    num_entries: int, position: str, name: str, phone: str, seed: int
) -> str:
    rng = _rng(seed)
    target_first, target_last = name.split(" ", 1)
    combos = [
        (first, last)
        for first in FIRST_NAMES
        for last in LAST_NAMES
        if (first, last) != (target_first, target_last)
    ]
    distractors = rng.sample(combos, num_entries - 1)

    target_idx = _target_index(num_entries, position)
    lines = []
    distractor_iter = iter(distractors)
    for index in range(num_entries):
        if index == target_idx:
            entry_name, entry_phone = name, phone
        else:
            first, last = next(distractor_iter)
            entry_name, entry_phone = f"{first} {last}", _phone_number(rng)
        lines.append(f"Name: {entry_name}, Phone: {entry_phone}")
    return "Phonebook:\n" + "\n".join(lines)


def load_dataset(**kwargs) -> dict:
    variant = kwargs.get("variant", "1k")
    if variant not in VARIANTS:
        raise ValueError(
            f"Unknown phonebook variant {variant!r}; expected one of {list(VARIANTS)}"
        )
    num_entries = VARIANTS[variant]

    docs = []
    variant_index = _VARIANT_ORDER.index(variant)
    doc_index = 0
    for position in POSITIONS:
        for _position_index in range(NUM_DOCS_PER_POSITION):
            seed = variant_index * 10_000 + doc_index
            rng = _rng(seed)
            first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
            name = f"{first} {last}"
            phone = _phone_number(rng)
            docs.append(
                {
                    "name": name,
                    "answer": phone,
                    "position": position,
                    "variant": variant,
                    "num_entries": num_entries,
                    "seed": seed,
                    "context": _build_context(num_entries, position, name, phone, seed),
                }
            )
            doc_index += 1

    return {"test": datasets.Dataset.from_list(docs)}


def process_results(doc: dict, results: list[str]) -> dict:
    prediction = (results[0] or "").strip() if results else ""
    score = 1.0 if prediction == doc["answer"] else 0.0
    output = {"acc": score}
    for position in POSITIONS:
        output[f"acc_{position}"] = (
            score if doc["position"] == position else float("nan")
        )
    return output
