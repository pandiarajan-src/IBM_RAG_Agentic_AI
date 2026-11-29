from icebreaker import index
from icebreaker.profiles import parse_profile


def test_add_and_list_people(loaded):
    assert index.list_people() == ["Elena Vasquez", "Marcus Okafor", "Priya Raman", "Sofia Rossi", "Tom Nguyen"]
    assert index.count_chunks() >= 25


def test_retrieval_is_limited_to_the_chosen_person(loaded):
    hits = index.retrieve("Marcus Okafor", "marathon running and jazz piano", k=8)
    assert hits and all(h.metadata["person"] == "Marcus Okafor" for h in hits)


def test_the_most_relevant_chunk_ranks_first(loaded):
    top = index.retrieve("Priya Raman", "bouldering and baking sourdough", k=3)[0]
    assert top.metadata["section"] in {"Interests", "Fun Fact"}
    assert 0 < top.score <= 1
    top = index.retrieve("Tom Nguyen", "beehives on the roof", k=1)[0]
    assert "beehives" in top.get_content()


def test_k_limits_the_number_of_chunks(loaded):
    assert len(index.retrieve("Priya Raman", "anything", k=2)) == 2


def test_adding_the_same_person_again_replaces_not_duplicates(samples_dir, loaded):
    before = index.count_chunks()
    index.add_person(parse_profile((samples_dir / "priya_raman.txt").read_text()))
    assert index.count_chunks() == before


def test_unknown_person_returns_nothing(loaded):
    assert index.retrieve("Nobody Here", "hobbies") == []


def test_long_sections_are_split_into_several_chunks(monkeypatch):
    monkeypatch.setenv("ICEBREAKER_CHUNK_SIZE", "64")
    monkeypatch.setenv("ICEBREAKER_CHUNK_OVERLAP", "8")
    text = " ".join(f"Sentence number {i} is about gardening and tomatoes." for i in range(40))
    docs = parse_profile(text, name="Long Writer")
    assert len(docs) == 1
    assert index.add_person(docs) > 3


def test_remove_person(loaded):
    index.remove_person("Tom Nguyen")
    assert "Tom Nguyen" not in index.list_people()
