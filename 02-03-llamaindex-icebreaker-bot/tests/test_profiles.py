import pytest

from icebreaker.profiles import ProfileError, load_profile_dir, parse_profile


def test_sample_profile_becomes_one_document_per_section(samples_dir):
    docs = parse_profile((samples_dir / "priya_raman.txt").read_text(), source="priya_raman.txt")
    assert [d.metadata["section"] for d in docs] == ["About", "Experience", "Education", "Interests", "Fun Fact"]
    assert all(d.metadata["person"] == "Priya Raman" for d in docs)


def test_every_chunk_names_the_person_so_it_stands_alone(samples_dir):
    docs = parse_profile((samples_dir / "priya_raman.txt").read_text())
    interests = next(d for d in docs if d.metadata["section"] == "Interests")
    assert interests.text.startswith("Priya Raman (Machine Learning Engineer at Northwind Labs, Austin, Texas) - Interests:")
    assert "bouldering" in interests.text


def test_source_is_kept_out_of_the_embedded_text(samples_dir):
    doc = parse_profile((samples_dir / "priya_raman.txt").read_text(), source="priya_raman.txt")[0]
    assert "priya_raman.txt" not in doc.get_content(metadata_mode="embed")


def test_free_text_needs_a_name_and_becomes_one_profile_section():
    docs = parse_profile("Loves chess and teaches kids on Saturdays.", name="Sam Lee")
    assert len(docs) == 1 and docs[0].metadata["section"] == "Profile"
    with pytest.raises(ProfileError, match="Add a name"):
        parse_profile("Loves chess.")


@pytest.mark.parametrize("text", ["", "   \n  ", "Name: Ghost\nHeadline: Nobody"])
def test_empty_profiles_are_rejected(text):
    with pytest.raises(ProfileError):
        parse_profile(text, name="Ghost")


def test_huge_paste_is_rejected():
    with pytest.raises(ProfileError, match="too long"):
        parse_profile("x" * 30_000, name="Big")


def test_load_dir_reads_all_five_people(samples_dir):
    assert len(load_profile_dir(samples_dir)) == 5


def test_load_dir_with_no_profiles_is_an_error(tmp_path):
    with pytest.raises(ProfileError):
        load_profile_dir(tmp_path)
