"""03. Personalization

Choose between Amazon ESCI listings and inspect the resulting sneaker ranking.
Each run starts with an empty profile.
"""

from searchfix.demo import load_products, personal_search


def main():
    products = load_products()
    search = personal_search(products)
    user = search.user("local")
    print("Original first result:", search("sneakers").labels[0])
    for group in ("controllers", "caps", "crayons"):
        pair = [p for p in products if p["group"] == group]
        for i, item in enumerate(pair, 1):
            print(i, item["title"])
        while True:
            choice = input("Pick 1 or 2, or press Enter to skip: ").strip()
            if choice in ("", "1", "2"):
                break
        if choice:
            i = int(choice) - 1
            user.prefer(positive=pair[i]["id"], negative=pair[1 - i]["id"])

    hits, trace = user("sneakers", k=4, explain=True)
    print("Your first result:", hits[0]["title"])
    print("Decision:", trace["decision"])
    print("Feedback applied:", sum(edit["applied"] for edit in trace["edits"].values()))


if __name__ == "__main__":
    main()
