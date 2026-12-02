"""Synthetic planner data with realistic tagging behaviour.

Real tagging data is personal and messy; this generator models the properties
that make tag recommendation hard, so the benchmark can tell methods apart:

* **Intents** (e.g. "homework", "gym session") with title templates and a
  canonical tag set. Several intents share vocabulary ("meeting", "call").
* **Personas**: each user mixes 2-3 personas, so their item distribution differs.
* **Personal vocabulary**: users rename canonical tags ("homework" -> "hw"),
  which content-only methods cannot know but personalised ones can learn.
* **Slot tags**: some users tag the course number / project / person
  ("10-601", "mom"), the tag text appears in the title.
* **Temporal tags**: "ddl-soon" when due < 48h after creation, "weekend",
  "evening" — only learnable from times, not text.
* **Noise**: missing tags (users are lazy) and occasional off-topic tags.

Everything is driven by a seeded ``random.Random`` -> fully reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from smart_tag.schema import Item, ItemKind

SLOTS: dict[str, list[str]] = {
    "course": ["10-601", "15-213", "15-445", "36-700", "10-701", "11-785", "21-241", "15-251"],
    "course_name": ["machine learning", "computer systems", "databases", "statistics",
                    "deep learning", "linear algebra", "algorithms", "operating systems"],
    "prof": ["Prof. Xing", "Prof. Pavlo", "Dr. Lee", "Prof. Wasserman"],
    "project": ["smart-tag", "billing-v2", "search revamp", "onboarding flow", "data pipeline",
                "mobile app", "infra migration"],
    "colleague": ["Alice", "Bob", "Priya", "Chen", "Marco", "Sara"],
    "family": ["mom", "dad", "grandma", "sister", "brother"],
    "kid": ["Emma", "Leo"],
    "friend": ["Jake", "Mia", "Tom", "Yuki", "Sam"],
    "food": ["ramen", "pizza", "sushi", "tacos", "hotpot", "thai food", "dim sum"],
    "restaurant": ["Noodle Bar", "Sushi Den", "Taco Spot", "Green Bowl", "Pho House"],
    "exercise": ["run", "leg day", "upper body", "yoga", "swim", "cycling", "HIIT"],
    "distance": ["3k", "5k", "10k", "half marathon"],
    "bill": ["rent", "electricity bill", "internet bill", "phone bill", "credit card",
             "water bill"],
    "grocery": ["milk", "eggs", "rice", "vegetables", "coffee beans", "bread", "fruit"],
    "store": ["Costco", "Trader Joe's", "Target", "Whole Foods", "Giant Eagle"],
    "doctor": ["dentist", "dermatologist", "eye doctor", "GP", "physical therapist"],
    "med": ["vitamin D", "allergy pills", "antibiotics", "melatonin"],
    "book": ["Atomic Habits", "Dune", "Deep Work", "SICP", "The Pragmatic Programmer"],
    "show": ["Severance", "The Bear", "Arcane", "Shogun"],
    "city": ["NYC", "Boston", "Seattle", "Chicago", "Tokyo", "SF"],
    "chore": ["laundry", "vacuum", "clean kitchen", "take out trash", "water plants",
              "clean bathroom"],
    "doc": ["design doc", "RFC", "quarterly report", "slides", "postmortem"],
    "paper": ["attention paper", "ResNet paper", "BERT paper", "diffusion survey"],
    "mood": ["good", "tired", "anxious", "productive", "great", "meh"],
    "amount": ["$12", "$45.30", "$8.50", "$120", "$23"],
}


@dataclass
class Intent:
    name: str
    kinds: dict[ItemKind, float]
    titles: list[str]
    tags: list[str]
    # tag derived from a slot value (e.g. course number), used by some users
    slot_tag: str | None = None
    notes: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    # due/start offset after creation, in hours (min, max)
    lead_hours: tuple[float, float] = (1, 72)
    # hours of day for events / due times (min, max)
    hours: tuple[int, int] = (9, 21)
    duration_min: tuple[int, int] = (30, 90)


T, E, R, M = ItemKind.TASK, ItemKind.EVENT, ItemKind.RECORD, ItemKind.REMINDER

INTENTS: list[Intent] = [
    # ---- student
    Intent("homework", {T: 0.85, M: 0.15},
           ["Finish {course} HW{n} programming part", "{course} homework {n}",
            "Do {course_name} problem set {n}", "Submit HW{n} for {course}",
            "Start {course_name} assignment {n} written part", "{course} hw{n} q{n2}-q{n3}"],
           ["homework", "school"], slot_tag="course", lead_hours=(4, 200), hours=(20, 23)),
    Intent("lecture", {E: 1.0},
           ["{course} lecture", "{course_name} lecture", "{course} recitation",
            "Lecture: {course_name}"], ["class", "school"], slot_tag="course",
           locations=["GHC 4401", "DH 2210", "Wean 7500", "Tepper 1403"],
           lead_hours=(2, 160), hours=(9, 16), duration_min=(50, 80)),
    Intent("exam", {E: 0.6, T: 0.4},
           ["{course} midterm", "{course_name} final exam", "Study for {course} midterm",
            "Review {course_name} for exam", "{course} quiz {n}"],
           ["exam", "school"], slot_tag="course", lead_hours=(24, 400), hours=(9, 18),
           duration_min=(80, 180)),
    Intent("office_hours", {E: 0.7, M: 0.3},
           ["{course} office hours", "OH with {prof}", "Go to {course} OH about HW{n}"],
           ["school", "meeting"], slot_tag="course", lead_hours=(2, 72), hours=(10, 18),
           duration_min=(30, 60)),
    Intent("research_reading", {T: 0.7, R: 0.3},
           ["Read {paper}", "Summarize {paper}", "Notes on {paper}",
            "Reading group: {paper}"], ["research", "reading"], lead_hours=(12, 240)),
    Intent("group_project", {E: 0.5, T: 0.5},
           ["{course} project meeting", "Sync with {friend} on {course} project",
            "{course_name} project milestone {n}", "Write {course} project report"],
           ["school", "project", "meeting"], slot_tag="course", lead_hours=(6, 300),
           duration_min=(30, 90)),
    # ---- software engineer
    Intent("standup", {E: 1.0}, ["Daily standup", "Team standup", "Standup - {project}"],
           ["work", "meeting"], lead_hours=(10, 24), hours=(9, 10), duration_min=(15, 15)),
    Intent("one_on_one", {E: 1.0}, ["1:1 with {colleague}", "1on1 {colleague}",
                                   "Weekly 1:1 with manager"],
           ["work", "meeting"], lead_hours=(24, 168), hours=(10, 17), duration_min=(30, 30)),
    Intent("code_task", {T: 1.0},
           ["Fix bug in {project}", "Implement {project} API endpoint",
            "Refactor {project} auth module", "Write tests for {project}",
            "Deploy {project} to staging", "Investigate {project} latency regression",
            "Review PR #{n}{n2}{n3} for {project}"],
           ["work", "coding"], slot_tag="project", lead_hours=(2, 120), hours=(10, 18)),
    Intent("work_doc", {T: 1.0},
           ["Write {doc} for {project}", "Draft {doc}", "Review {colleague}'s {doc}",
            "Update {project} {doc}"], ["work", "writing"], slot_tag="project",
           lead_hours=(8, 200), hours=(10, 18)),
    Intent("work_meeting", {E: 1.0},
           ["{project} planning meeting", "Design review: {project}",
            "Sprint retro", "Meeting with {colleague} about {project}", "All hands"],
           ["work", "meeting"], slot_tag="project", lead_hours=(4, 200), hours=(10, 17),
           duration_min=(30, 60)),
    Intent("oncall", {M: 0.6, T: 0.4},
           ["On-call handoff", "Check {project} alerts", "On-call shift starts",
            "Write postmortem for {project} incident"], ["work", "oncall"],
           slot_tag="project", lead_hours=(1, 48)),
    Intent("interview", {E: 0.7, T: 0.3},
           ["Interview candidate for {project} team", "Phone screen with candidate",
            "Write interview feedback", "Prep for job interview at {city} office"],
           ["work", "interview"], lead_hours=(12, 200), hours=(10, 17), duration_min=(45, 60)),
    # ---- parent / family
    Intent("kid_school", {E: 0.5, M: 0.3, T: 0.2},
           ["Pick up {kid} from school", "Parent-teacher conference for {kid}",
            "Sign {kid}'s permission slip", "Pack {kid}'s lunch", "Drop {kid} at school"],
           ["family", "kids"], slot_tag="kid", lead_hours=(1, 72), hours=(7, 16),
           duration_min=(15, 45)),
    Intent("kid_activity", {E: 1.0},
           ["{kid}'s soccer practice", "{kid} piano lesson", "{kid}'s swim class",
            "Birthday party for {kid}'s friend"], ["family", "kids"], slot_tag="kid",
           lead_hours=(12, 168), hours=(15, 19), duration_min=(45, 120)),
    Intent("call_family", {M: 0.6, T: 0.4},
           ["Call {family}", "Video call with {family}", "Text {family} back",
            "Send {family} photos"], ["family"], slot_tag="family", lead_hours=(1, 48),
           hours=(18, 22)),
    Intent("family_event", {E: 1.0},
           ["Dinner with {family}", "{family}'s birthday", "Visit {family}",
            "Family game night"], ["family", "social"], slot_tag="family",
           lead_hours=(24, 400), hours=(17, 20), duration_min=(90, 180)),
    # ---- fitness
    Intent("workout", {E: 0.6, R: 0.4},
           ["Gym: {exercise}", "{exercise} session", "Morning {exercise}",
            "{exercise} with {friend}", "Did {exercise}, felt {mood}"],
           ["fitness", "health"], lead_hours=(2, 48), hours=(6, 8), duration_min=(30, 75)),
    Intent("run_log", {R: 1.0}, ["Ran {distance} in {n}{n2} min", "{distance} run, {mood}",
                                 "Long run {distance}"],
           ["fitness", "running", "health"], lead_hours=(0, 0), hours=(6, 8)),
    Intent("race", {E: 0.7, T: 0.3}, ["{distance} race in {city}", "Register for {distance}",
                                       "Pick up {distance} race bib"],
           ["fitness", "running"], lead_hours=(72, 1000), hours=(7, 9), duration_min=(60, 240)),
    Intent("meal_log", {R: 1.0}, ["Lunch: {food}", "Dinner: {food} at {restaurant}",
                                  "Breakfast oats + {grocery}", "Meal prep {food}"],
           ["food", "health"], lead_hours=(0, 0), hours=(8, 20)),
    # ---- health
    Intent("doctor", {E: 0.6, M: 0.4},
           ["{doctor} appointment", "See {doctor}", "Book {doctor} appointment",
            "{doctor} checkup"], ["health", "appointment"], lead_hours=(24, 500),
           hours=(9, 16), duration_min=(30, 60)),
    Intent("medication", {M: 0.9, R: 0.1}, ["Take {med}", "Refill {med} prescription",
                                            "Pick up {med} from pharmacy"],
           ["health", "medication"], lead_hours=(0.5, 24), hours=(8, 22)),
    Intent("sleep_mood", {R: 1.0}, ["Slept {n} hours, feeling {mood}", "Mood: {mood}",
                                    "Journal: today was {mood}"],
           ["journal", "health"], lead_hours=(0, 0), hours=(21, 23)),
    # ---- home / finance / errands
    Intent("bill", {T: 0.6, M: 0.4}, ["Pay {bill}", "{bill} due", "Set up autopay for {bill}"],
           ["finance", "bills"], lead_hours=(4, 240), hours=(9, 21)),
    Intent("expense", {R: 1.0}, ["Spent {amount} on {food}", "{amount} at {store}",
                                 "Paid {amount} for {bill}"],
           ["finance", "expense"], lead_hours=(0, 0)),
    Intent("groceries", {T: 0.7, M: 0.3},
           ["Buy {grocery} and {grocery2}", "Grocery run to {store}", "Get {grocery} at {store}",
            "Pick up {grocery}"], ["errands", "shopping"], lead_hours=(1, 72), hours=(17, 20)),
    Intent("chores", {T: 0.7, M: 0.3}, ["{chore}", "Do the {chore}", "{chore} and {chore2}"],
           ["home", "chores"], lead_hours=(1, 72), hours=(9, 21)),
    Intent("taxes", {T: 1.0}, ["File taxes", "Gather W-2 for taxes", "Submit FAFSA",
                               "Renew driver's license", "Renew passport"],
           ["finance", "admin"], lead_hours=(24, 600)),
    # ---- social / leisure
    Intent("hangout", {E: 1.0},
           ["Dinner with {friend} at {restaurant}", "{food} with {friend}",
            "Coffee with {friend}", "Board games at {friend}'s", "Drinks with {friend}"],
           ["social", "friends"], slot_tag="friend", lead_hours=(6, 200), hours=(18, 21),
           duration_min=(60, 180)),
    Intent("birthday", {M: 0.6, T: 0.4},
           ["{friend}'s birthday", "Buy gift for {friend}", "Wish {friend} happy birthday"],
           ["social", "birthday"], slot_tag="friend", lead_hours=(12, 400)),
    Intent("travel", {E: 0.5, T: 0.5},
           ["Flight to {city}", "Book hotel in {city}", "Pack for {city} trip",
            "Trip to {city}", "Check in for {city} flight"], ["travel"], lead_hours=(24, 800),
           hours=(6, 20), duration_min=(120, 360)),
    Intent("leisure_read", {R: 0.6, T: 0.4},
           ["Finished reading {book}", "Read 30 pages of {book}", "Start {book}",
            "Notes from {book}"], ["reading", "personal"], lead_hours=(0, 72), hours=(20, 23)),
    Intent("watch", {R: 0.7, E: 0.3}, ["Watched {show} ep {n}", "{show} finale",
                                       "Movie night: {show}"],
           ["entertainment", "personal"], lead_hours=(0, 48), hours=(20, 23),
           duration_min=(45, 120)),
]

PERSONAS: dict[str, dict[str, float]] = {
    "student": {"homework": 5, "lecture": 4, "exam": 2, "office_hours": 2, "group_project": 2,
                "research_reading": 1, "hangout": 1.5, "groceries": 1, "call_family": 1,
                "expense": 0.5},
    "researcher": {"research_reading": 4, "lecture": 1, "work_doc": 1, "work_meeting": 1.5,
                   "one_on_one": 1, "code_task": 2, "exam": 0.3, "homework": 0.5},
    "engineer": {"code_task": 5, "standup": 3, "work_meeting": 3, "one_on_one": 1.5,
                 "work_doc": 2, "oncall": 1.5, "interview": 1},
    "parent": {"kid_school": 4, "kid_activity": 3, "call_family": 1, "family_event": 1.5,
               "groceries": 2.5, "chores": 3, "bill": 1.5, "doctor": 1},
    "athlete": {"workout": 5, "run_log": 4, "race": 1, "meal_log": 3, "sleep_mood": 1.5},
    "adulting": {"bill": 3, "expense": 4, "taxes": 1, "chores": 2, "groceries": 2,
                 "doctor": 1, "medication": 1.5},
    "social": {"hangout": 4, "birthday": 2, "travel": 1.5, "watch": 2, "leisure_read": 1.5,
               "family_event": 1, "call_family": 1},
    "wellness": {"sleep_mood": 4, "medication": 2, "doctor": 1.5, "meal_log": 2,
                 "workout": 2, "leisure_read": 1},
}

# canonical tag -> personal alternatives a user may adopt instead
ALIASES: dict[str, list[str]] = {
    "homework": ["hw", "assignment", "psets"],
    "school": ["cmu", "uni", "academic"],
    "class": ["lecture", "course"],
    "work": ["job", "office", "career"],
    "meeting": ["mtg", "sync"],
    "coding": ["dev", "engineering"],
    "fitness": ["gym", "workout", "exercise"],
    "health": ["wellness", "self-care"],
    "family": ["home", "fam"],
    "kids": ["children", "parenting"],
    "finance": ["money", "budget"],
    "errands": ["todo-out", "chores"],
    "shopping": ["groceries"],
    "social": ["friends", "people"],
    "friends": ["social"],
    "personal": ["me-time", "hobby"],
    "journal": ["diary", "log"],
    "travel": ["trip"],
    "food": ["meals", "diet"],
}

URGENT_ALIASES = ["ddl-soon", "urgent", "asap"]


@dataclass
class UserStyle:
    user_id: str
    personas: list[str]
    alias: dict[str, str]
    p_keep: float            # probability each canonical tag is kept
    p_slot_tag: float        # probability of adding the slot value as a tag
    urgent_tag: str | None   # tag used for items due within 48h, if any
    p_urgent: float
    uses_weekend: bool
    uses_kind_tag: bool      # e.g. tags every record with "log"
    p_noise: float
    n_items: int


def _make_user(rng: random.Random, uid: str) -> UserStyle:
    personas = rng.sample(list(PERSONAS), k=rng.choice([1, 2, 2, 3]))
    alias = {c: rng.choice(alts) for c, alts in ALIASES.items() if rng.random() < 0.35}
    return UserStyle(
        user_id=uid,
        personas=personas,
        alias=alias,
        p_keep=rng.uniform(0.6, 0.95),
        p_slot_tag=rng.choice([0.0, 0.0, 0.5, 0.9]),
        urgent_tag=rng.choice([None, *URGENT_ALIASES]),
        p_urgent=rng.uniform(0.6, 0.95),
        uses_weekend=rng.random() < 0.3,
        uses_kind_tag=rng.random() < 0.25,
        p_noise=rng.uniform(0.0, 0.08),
        n_items=int(rng.lognormvariate(4.9, 0.5)),  # median ~135
    )


def _fill(rng: random.Random, template: str, chosen: dict[str, str]) -> str:
    vals: dict[str, str] = {}
    for key, options in SLOTS.items():
        vals[key] = chosen.get(key) or rng.choice(options)
        vals[key + "2"] = rng.choice(options)
    vals.update(n=str(rng.randint(1, 9)), n2=str(rng.randint(0, 9)), n3=str(rng.randint(0, 9)))
    return template.format(**vals)


def _slot_of(template: str, slot: str) -> bool:
    return "{" + slot + "}" in template


def generate(
    n_users: int = 40, seed: int = 0, start: datetime = datetime(2026, 1, 5),
    days: int = 330,
) -> list[Item]:
    rng = random.Random(seed)
    by_name = {i.name: i for i in INTENTS}
    items: list[Item] = []
    for u in range(n_users):
        style = _make_user(rng, f"u{u:03d}")
        weights: dict[str, float] = {}
        for p in style.personas:
            for name, w in PERSONAS[p].items():
                weights[name] = weights.get(name, 0) + w
        names, ws = list(weights), list(weights.values())
        # each user has a favourite few slot values (their courses, team, friends)
        fav = {k: rng.sample(v, k=min(len(v), rng.randint(2, 3))) for k, v in SLOTS.items()}
        for j in range(style.n_items):
            intent = by_name[rng.choices(names, ws)[0]]
            kind = rng.choices(list(intent.kinds), list(intent.kinds.values()))[0]
            template = rng.choice(intent.titles)
            chosen = {k: rng.choice(v) for k, v in fav.items()}
            title = _fill(rng, template, chosen)
            if rng.random() < 0.15:  # casual typing
                title = title.lower()

            created = (start + timedelta(days=rng.uniform(0, days))).replace(hour=rng.randint(7, 23), minute=rng.randint(0, 59),
                                      second=0, microsecond=0)
            s = e = None
            if kind == ItemKind.RECORD:
                s = created
            else:
                lead = rng.uniform(*intent.lead_hours)
                s = (created + timedelta(hours=lead)).replace(second=0, microsecond=0)
                if kind in (ItemKind.EVENT, ItemKind.TASK):
                    s = s.replace(hour=rng.randint(*intent.hours), minute=rng.choice([0, 30]))
                    if s < created:
                        s += timedelta(days=1)
                if kind == ItemKind.EVENT:
                    e = s + timedelta(minutes=rng.randint(*intent.duration_min))

            loc = rng.choice(intent.locations) if intent.locations and rng.random() < 0.6 else ""

            # ---- tagging behaviour
            tags: list[str] = []
            for c in intent.tags:
                if rng.random() < style.p_keep:
                    tags.append(style.alias.get(c, c))
            if (intent.slot_tag and _slot_of(template, intent.slot_tag)
                    and rng.random() < style.p_slot_tag):
                tags.append(chosen[intent.slot_tag])
            if (style.urgent_tag and kind in (ItemKind.TASK, ItemKind.REMINDER) and s
                    and (s - created) < timedelta(hours=48) and rng.random() < style.p_urgent):
                tags.append(style.urgent_tag)
            if style.uses_weekend and kind == ItemKind.EVENT and s and s.weekday() >= 5:
                tags.append("weekend")
            if style.uses_kind_tag and kind == ItemKind.RECORD:
                tags.append("log")
            if rng.random() < style.p_noise:
                noise = rng.choice([t for i in INTENTS for t in i.tags])
                tags.append(style.alias.get(noise, noise))
            if not tags:
                tags.append(style.alias.get(intent.tags[0], intent.tags[0]))

            items.append(Item(
                id=f"{style.user_id}-{j:04d}", user_id=style.user_id, kind=kind, title=title,
                location=loc, created_at=created, start=s, end=e, tags=tags,
            ))
    items.sort(key=lambda it: it.created_at)
    return items
