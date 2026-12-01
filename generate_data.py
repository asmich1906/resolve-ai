"""Create complaints_181.csv: 250 CM Helpline 181 complaints with two planted patterns.

Pattern A — Sehore Ward-4, MPPKVVCL:
    18 handpump/motor burnout-after-6pm tickets marked Satisfactory Closed,
    then 14 new tickets with the same complaint inside the next 20 days.

Pattern B — Bhopal Ward-12:
    6 Urban Admin road-digging tickets, then 12 PHE water-pipe-burst tickets
    three days later, along the same stretch of road.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
TOTAL = 250
OUT_PATH = Path(__file__).resolve().parent / "complaints_181.csv"

COLUMNS = [
    "ticket_id",
    "timestamp",
    "citizen_name",
    "phone",
    "district",
    "ward",
    "lat",
    "lon",
    "department",
    "complaint_text",
    "status",
    "closure_date",
]

DISTRICT_CENTER = {
    "Bhopal": (23.2599, 77.4126),
    "Vidisha": (23.5251, 77.8081),
    "Sehore": (23.2030, 77.0850),
    "Raisen": (23.3315, 77.7890),
}

WARDS = [f"Ward-{i}" for i in range(1, 16)]

FIRST_NAMES = [
    "Ramesh", "Sunita", "Imran", "Priya", "Ghanshyam", "Aarti", "Suresh",
    "Farida", "Mohan", "Kavita", "Abdul", "Deepak", "Meena", "Vikram",
    "Pooja", "Rakesh", "Shabnam", "Anil", "Lakshmi", "Naveen", "Geeta",
    "Salim", "Anita", "Harish", "Rekha", "Yusuf", "Bhavna", "Dinesh",
    "Kiran", "Javed", "Seema", "Prakash", "Nazma", "Ashok", "Radha",
    "Imran", "Sanjay", "Lata", "Firoz", "Kamla",
]
LAST_NAMES = [
    "Kushwaha", "Sharma", "Khan", "Verma", "Malviya", "Yadav", "Bee",
    "Sen", "Rahim", "Rajput", "Singh", "Chouhan", "Dangi", "Bano",
    "Joshi", "Rathore", "Patel", "Qureshi", "Thakur", "Ahirwar",
    "Prajapati", "Meena", "Solanki", "Ali", "Dwivedi", "Sahu",
]

# Sehore Ward-4: 18 closures, then 14 recurrences inside 20 days of that closure.
SEHORE_CLOSED_DAY = datetime(2026, 10, 1, 9, 0, 0)
SEHORE_CLOSURE = datetime(2026, 10, 6).date()
SEHORE_REPEAT_START = datetime(2026, 10, 7, 8, 30, 0)

# Bhopal Ward-12: digging on one day, pipe bursts exactly three days later.
DIG_DAY = datetime(2026, 11, 4, 8, 0, 0)
BURST_DAY = DIG_DAY + timedelta(days=3)

SEHORE_ANCHOR = (23.2112, 77.0915)
ROAD_ANCHOR = (23.2310, 77.3980)


def _name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def _phone(rng: random.Random) -> str:
    return rng.choice("6789") + "".join(str(rng.randint(0, 9)) for _ in range(9))


def _jitter(rng: random.Random, lat: float, lon: float, scale: float = 0.018) -> tuple[float, float]:
    return (
        round(lat + rng.uniform(-scale, scale), 6),
        round(lon + rng.uniform(-scale, scale), 6),
    )


def _row(
    rng: random.Random,
    when: datetime,
    district: str,
    ward: str,
    lat: float,
    lon: float,
    department: str,
    text: str,
    status: str,
    closure,
) -> dict:
    return {
        "timestamp": when.strftime("%Y-%m-%d %H:%M:%S"),
        "citizen_name": _name(rng),
        "phone": _phone(rng),
        "district": district,
        "ward": ward,
        "lat": lat,
        "lon": lon,
        "department": department,
        "complaint_text": text,
        "status": status,
        "closure_date": "" if closure is None else closure.strftime("%Y-%m-%d"),
    }


def _burnout_closed_text(rng: random.Random, n: int) -> str:
    leads = [
        f"Sehore Ward-4 mein shaam 6pm ke baad handpump ka motor burnout ho gaya. Ticket note {n}.",
        f"Kal 6pm ke baad voltage gira aur handpump motor burnout ho gaya, Sehore Ward-4. Paani band hai.",
        f"Handpump motor burnout 6pm ke baad ho raha hai Ward-4 Sehore. Mechanic bola low voltage hai.",
        f"Raat 6pm ke baad light kamzor padti hai, handpump ka motor burnout ho gaya. Bachchon ke liye paani nahi.",
        f"Public handpump ka motor burnout ho gaya, hamesha 6pm ke baad. Sehore Ward-4, mohalla bina paani.",
    ]
    return rng.choice(leads)


def _burnout_new_text(rng: random.Random, n: int) -> str:
    leads = [
        f"Phir se 6pm ke baad handpump motor burnout ho gaya Sehore Ward-4. Pichhli baar Satisfactory Closed kiya tha, paani phir band hai.",
        f"Naya case: 6pm ke baad handpump ka motor burnout. Sehore Ward-4. Purani complaint band karke chale gaye the.",
        f"Shaam 6pm ke baad handpump motor burnout ho gaya, doosri baar is mahine. Ward-4 Sehore, supply nahi aa rahi.",
        f"Handpump motor burnout 6pm ke baad. Voltage giri aur motor jal gaya. Sehore Ward-4, kripya feeder check karein.",
        f"Ward-4 Sehore: 6pm ke baad handpump motor burnout. Ghar aur school dono bina paani. Yeh naya ticket hai.",
    ]
    return rng.choice(leads) + f" Ref {n}."


def _digging_text(rng: random.Random, n: int) -> str:
    leads = [
        "Bhopal Ward-12 mein road digging chal rahi hai, sadak beech se khod ke chhod di, gaadi nahi nikal rahi.",
        "Road digging ke baad Ward-12 ki sadak par khula gaddha hai, raat ko bina light ke accident ka dar.",
        "Urban Admin ki road digging ne Ward-12 Bhopal ki gali todd di. Mitti aur patthar sadak par pade hain.",
        "Ward-12 Bhopal: road digging ho gayi aur sadak restore nahi hui. School bus atak gayi.",
        "Road digging se Ward-12 ka rasta band jaisa ho gaya hai. Barricade bhi nahi lagaya.",
        "Bhopal Ward-12 road digging, pipeline ke upar se sadak khod di gayi hai. Kripya turant bharwayein.",
    ]
    return leads[n % len(leads)]


def _burst_text(rng: random.Random, n: int) -> str:
    leads = [
        "Bhopal Ward-12 mein water pipe burst ho gayi hai, sadak par paani bah raha hai aur supply band hai.",
        "Road ke niche se water pipe burst, PHE line fat gayi Ward-12 Bhopal. Colony bina paani.",
        "Water pipe burst ho gayi jahan road khodi gayi thi. Ward-12 Bhopal, gharo mein ek boond nahi.",
        "Ward-12 Bhopal: water pipe burst, gali mein ghutne tak paani. PHE line turant band karein.",
        "Kal se water pipe burst hai Ward-12. Sadak par nadi jaise paani, peene ka paani nahi aa raha.",
        "Water pipe burst, main line fat gayi Bhopal Ward-12. Tanker bhi nahi aaya.",
    ]
    return leads[n % len(leads)]


BACKGROUND = [
    ("PHE", "PHE", [
        "Hamare ward mein do din se paani nahi aa raha, subah ki supply band hai.",
        "Handpump ka handle toot gaya hai, log door se paani la rahe hain.",
        "Paani peela aa raha hai, bachchon ko pet ki problem ho rahi hai.",
        "Pipeline se dheere dheere leak ho raha hai, gali geeli rehti hai.",
        "Tanker maanga tha lekin aaj tak nahi aaya, ghar mein paani khatam hai.",
        "Water pressure bahut kam hai, tank bhar hi nahi raha.",
        "Nalka khula chhoot gaya hai, paani bekaar beh raha hai.",
        "मोहल्ले में तीन दिन से पानी नहीं आ रहा, सुबह की सप्लाई बंद है।",
        "हैंडपंप खराब है, महिलाओं को आधा किलोमीटर दूर जाना पड़ रहा है।",
        "पानी गंदा आ रहा है, बर्तन में मिट्टी जम रही है।",
    ]),
    ("MPPKVVCL", "MPPKVVCL", [
        "Kal raat se bijli nahi hai, transformer se aawaz aa rahi thi.",
        "Bill bahut zyada aaya hai, meter tezi se ghoom raha hai.",
        "Pole ki tar spark kar rahi hai, bachche us raaste se jaate hain.",
        "Din mein supply aati hai lekin raat ko 10 baje kat jaati hai.",
        "Naya connection ke liye apply kiya, teen hafte ho gaye koi update nahi.",
        "Transformer phat gaya hai, poori line band hai.",
        "बिजली दो दिन से गुल है, फ्रिज का सामान खराब हो गया।",
        "मीटर तेज चल रहा है, बिल अचानक दोगुना आ गया।",
        "खंभे से तार लटक रही है, बारिश में खतरा है।",
    ]),
    ("Urban Admin", "Urban Admin", [
        "Sadak par bada gaddha hai, bike wale gir rahe hain.",
        "Barish ka paani nali mein nahi ja raha, gali mein bhar gaya hai.",
        "Divider toot gaya hai, raat ko gaadi seedha aa jaati hai.",
        "Sadak par mitti aur gittar bikhra pada hai, dhool se saans phoolti hai.",
        "Gali ki sadak dhas gayi hai, ambulance nahi ghus pa rahi.",
        "सड़क पर गहरा गड्ढा हो गया है, बच्चे गिर रहे हैं।",
        "नाली जाम है, सड़क पर गंदा पानी भरा रहता है।",
        "मेन रोड पर स्पीड ब्रेकर टूट गया है।",
    ]),
]


def _background_rows(rng: random.Random, count: int) -> list[dict]:
    rows = []
    start = datetime(2026, 9, 1, 8, 0, 0)
    end = datetime(2026, 11, 28, 19, 0, 0)
    span = int((end - start).total_seconds())
    statuses = ["Open", "In Progress", "Satisfactory Closed", "Unsatisfactory", "Closed"]
    weights = [0.28, 0.22, 0.30, 0.12, 0.08]

    for _ in range(count):
        district = rng.choice(list(DISTRICT_CENTER))
        ward = rng.choice(WARDS)
        lat, lon = _jitter(rng, *DISTRICT_CENTER[district])
        when = start + timedelta(seconds=rng.randint(0, span))
        _dept_key, department, texts = rng.choice(BACKGROUND)
        text = rng.choice(texts)
        status = rng.choices(statuses, weights=weights, k=1)[0]
        closure = None
        if status in {"Satisfactory Closed", "Unsatisfactory", "Closed"}:
            closure = (when + timedelta(days=rng.randint(1, 12))).date()
        rows.append(
            _row(rng, when, district, ward, lat, lon, department, text, status, closure)
        )
    return rows


def _sehore_burnout_rows(rng: random.Random) -> list[dict]:
    rows = []
    for i in range(18):
        when = SEHORE_CLOSED_DAY + timedelta(hours=i * 5, minutes=rng.randint(0, 40))
        lat = round(SEHORE_ANCHOR[0] + (i % 6) * 0.00045, 6)
        lon = round(SEHORE_ANCHOR[1] + (i % 3) * 0.00040, 6)
        rows.append(
            _row(
                rng,
                when,
                "Sehore",
                "Ward-4",
                lat,
                lon,
                "MPPKVVCL",
                _burnout_closed_text(rng, i + 1),
                "Satisfactory Closed",
                SEHORE_CLOSURE,
            )
        )
    for i in range(14):
        # 7 Oct through 20 Oct: after the 6 Oct closure, and inside 20 days of it.
        when = SEHORE_REPEAT_START + timedelta(days=i, hours=(i % 4), minutes=rng.randint(0, 40))
        lat = round(SEHORE_ANCHOR[0] + 0.0008 + (i % 5) * 0.00042, 6)
        lon = round(SEHORE_ANCHOR[1] - 0.0003 + (i % 4) * 0.00038, 6)
        rows.append(
            _row(
                rng,
                when,
                "Sehore",
                "Ward-4",
                lat,
                lon,
                "MPPKVVCL",
                _burnout_new_text(rng, i + 1),
                "Open",
                None,
            )
        )
    return rows


def _bhopal_road_water_rows(rng: random.Random) -> list[dict]:
    rows = []
    for i in range(6):
        when = DIG_DAY + timedelta(hours=i, minutes=rng.randint(5, 40))
        lat = round(ROAD_ANCHOR[0] + i * 0.00015, 6)
        lon = round(ROAD_ANCHOR[1] + i * 0.00055, 6)
        rows.append(
            _row(
                rng,
                when,
                "Bhopal",
                "Ward-12",
                lat,
                lon,
                "Urban Admin",
                _digging_text(rng, i),
                "In Progress",
                None,
            )
        )
    for i in range(12):
        when = BURST_DAY + timedelta(hours=i % 10, minutes=rng.randint(0, 45))
        lat = round(ROAD_ANCHOR[0] + 0.0002 + (i % 6) * 0.00015, 6)
        lon = round(ROAD_ANCHOR[1] + 0.0002 + (i % 6) * 0.00055, 6)
        rows.append(
            _row(
                rng,
                when,
                "Bhopal",
                "Ward-12",
                lat,
                lon,
                "PHE",
                _burst_text(rng, i),
                "Open",
                None,
            )
        )
    return rows


def build_frame(rng: random.Random) -> pd.DataFrame:
    planted = _sehore_burnout_rows(rng) + _bhopal_road_water_rows(rng)
    background = _background_rows(rng, TOTAL - len(planted))
    frame = pd.DataFrame(background + planted)
    frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    frame.insert(0, "ticket_id", [f"181-2026-{i:05d}" for i in range(1, len(frame) + 1)])
    return frame[COLUMNS]


def main() -> None:
    rng = random.Random(SEED)
    frame = build_frame(rng)
    frame.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(frame)} rows to {OUT_PATH}")
    print(f"Columns: {', '.join(frame.columns)}")
    print(frame["district"].value_counts().to_string())
    print(frame["department"].value_counts().to_string())


if __name__ == "__main__":
    main()
