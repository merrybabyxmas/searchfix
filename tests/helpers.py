"""Small deterministic providers for isolated unit tests."""

from searchfix import IndividualSpace

WATCH = ["pixel 8 smartphone", "pixel 8 case"]


def retrieve(query):
    return [
        {"id": "case", "title": "Pixel 8 · Leather case", "score": 1.0},
        {"id": "device", "title": "Pixel 8 · Smartphone", "score": 0.96},
        {"id": "charger", "title": "Pixel 8 · Charger", "score": 0.71},
    ]


def pens(query):
    return [
        dict(id="b", title="Blue pen", score=1.0),
        dict(id="a", title="Red pen", score=1.0),
    ]


def catalog():
    return IndividualSpace.fit(
        ["red", "blue", "a", "b"],
        ["cup", "cup", "pen", "pen"],
        [[1, 0], [0, 1], [1, 0], [0, 1]],
        version="colors-1",
    )


def query_results(q):
    # A different catalog for every query, with close top scores.
    return [
        {"id": q + "-a", "title": "Generic accessory", "score": 1},
        {
            "id": q + "-b",
            "title": ("stand" if q == "unrelated 7" else q + " smartphone"),
            "score": 0.99,
        },
        {"id": q + "-c", "title": "USB cable", "score": 0},
    ]


def scores(q, rows):
    return [row["score"] for row in rows]


def judge(q, titles):
    return [float(q in title) for title in titles]


def region_results(q):
    return [
        dict(id="case", title="Replacement protective cover", score=1),
        dict(id="phone", title="Pixel 8 smartphone", score=0.99),
        dict(id="other", title="Earbuds", score=0.01),
    ]


def apple_results():
    return [
        dict(id="a", title="apple fruit", score=0.0),
        dict(id="b", title="apple phone", score=0.0),
    ]
