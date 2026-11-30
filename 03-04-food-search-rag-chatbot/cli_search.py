"""
Lab 07 - cli_search.py : an INTERACTIVE food search in the terminal
===================================================================

Run it:   uv run python cli_search.py

No web framework, no mouse: just a menu, `input()` and `print()`. This is the
"restaurant front desk": it asks the customer what they want and hands the order to
the kitchen (food_core.py). Notice how SHORT this file is - all hard work is in
food_core.py. Keeping the user interface thin is a habit worth learning.

Menu:
  1 Search by meaning           "something sweet for dessert"
  2 Search with filters         cuisine + max calories + ingredient
  3 Find foods similar to one   "more like Apple Pie"
  4 Add a food                  (CREATE)  - searchable immediately
  5 Update a food's calories    (UPDATE)  - re-embedded immediately
  6 Delete a food               (DELETE)
  7 Show how the score is made  (numpy vs Chroma)
  0 Quit
"""

import food_core as core

MENU = """
==================== FOOD SEARCH ====================
 1) Search by meaning        4) Add a food
 2) Search with filters      5) Update a food's calories
 3) Find similar to a food   6) Delete a food
 7) Explain a similarity score
 0) Quit
"""


def ask(prompt, default=None):
    """Ask a question; an empty answer returns `default`."""
    answer = input(prompt).strip()
    return answer if answer else default


def ask_number(prompt):
    """Ask for a number; an empty or invalid answer returns None (= "no limit")."""
    answer = ask(prompt)
    try:
        return float(answer) if answer else None
    except ValueError:
        print("  (that was not a number, ignoring it)")
        return None


def show_results(results):
    """Print search results as a small table. Similarity: 1.00 = perfect match."""
    if not results:
        print("  No foods matched. Try fewer filters.")
        return
    print(f"  {'#':<3}{'Similarity':<12}{'Food':<28}{'Cuisine':<11}{'kcal':<6}Method")
    for rank, hit in enumerate(results, start=1):
        print(
            f"  {rank:<3}{hit['similarity']:<12.2f}{hit['name']:<28}"
            f"{hit['cuisine']:<11}{hit['calories']:<6}{hit['cooking_method']}"
        )


# ---------------------------------------------------------------------------
# One small function per menu choice
# ---------------------------------------------------------------------------
def do_search(collection):
    query = ask("What are you in the mood for? ")
    if query:
        show_results(core.search_foods(collection, query))


def do_filtered_search(collection):
    query = ask("What are you in the mood for? ")
    if not query:
        return
    print(f"  Cuisines available: {', '.join(core.known_cuisines(collection))}")
    cuisine = ask("  Cuisine (Enter = any): ")
    max_calories = ask_number("  Max calories (Enter = no limit): ")
    ingredient = ask("  Must contain ingredient (Enter = any): ")
    show_results(
        core.search_foods(
            collection, query, cuisine=cuisine, max_calories=max_calories,
            ingredient=ingredient,
        )
    )


def do_similar(collection):
    """'More like this': use an existing food's own TEXT as the question."""
    food_id = ask("Food id (see the # shown by searches; e.g. 6): ")
    food = core.get_food(collection, food_id) if food_id else None
    if food is None:
        print("  No food with that id.")
        return
    print(f"  Foods similar to {food['food_name']}:")
    # n_results + 1 because the best match is always the food itself - we skip it.
    hits = core.search_foods(collection, core.food_to_text(food), n_results=6)
    show_results([hit for hit in hits if hit["id"] != str(food["food_id"])][:5])


def do_add(collection):
    name = ask("Name: ")
    if not name:
        return
    food = {
        "food_name": name,
        "food_description": ask("Short description: ", ""),
        "cuisine_type": ask("Cuisine: ", "Unknown"),
        "cooking_method": ask("Cooking method: ", "Unknown"),
        "food_calories_per_serving": ask_number("Calories per serving: ") or 0,
        "food_ingredients": [i.strip() for i in ask("Ingredients (comma separated): ", "").split(",") if i.strip()],
    }
    saved = core.add_food(collection, food)
    print(f"  Added '{saved['food_name']}' with id {saved['food_id']}. Try searching for it!")


def do_update(collection):
    food_id = ask("Id of the food to update: ")
    calories = ask_number("New calories per serving: ")
    if not food_id or calories is None:
        return
    updated = core.update_food(collection, food_id, {"food_calories_per_serving": calories})
    print("  Updated." if updated else "  No food with that id.")


def do_delete(collection):
    food_id = ask("Id of the food to delete: ")
    if food_id and core.delete_food(collection, food_id):
        print(f"  Deleted food {food_id}. It will no longer appear in any search.")
    else:
        print("  No food with that id.")


def do_explain(collection):
    query = ask("Query: ")
    food_id = ask("Food id to compare with: ")
    if not (query and food_id):
        return
    by_chroma, by_hand = core.explain_similarity(collection, query, food_id)
    print(f"  Chroma says similarity = {by_chroma:.4f}")
    print(f"  numpy  says similarity = {by_hand:.4f}   (same number: it IS cosine similarity)")


ACTIONS = {
    "1": do_search, "2": do_filtered_search, "3": do_similar,
    "4": do_add, "5": do_update, "6": do_delete, "7": do_explain,
}


def main(collection=None):
    """The classic CLI loop: show menu -> read choice -> do it -> repeat."""
    if collection is None:
        core.require_embedding_model()  # friendly message if Ollama is not ready
        collection = core.build_collection(core.load_foods())
    while True:
        print(MENU)
        choice = ask("Choose: ", "")
        if choice == "0":
            print("Bye!")
            break
        action = ACTIONS.get(choice)
        if action is None:
            print("  Please choose a number from the menu.")
            continue
        try:
            action(collection)
        except (EOFError, KeyboardInterrupt):
            raise
        except Exception as error:  # one bad input must not crash the whole program
            print(f"  Something went wrong: {error}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
