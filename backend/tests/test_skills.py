import pytest

from meeting_copilot_backend.skills import MAX_SKILL_BYTES, parse_skill


def test_front_matter_and_optional_fields_are_parsed() -> None:
    skill = parse_skill(
        "architecture.md",
        b"---\nname: Reviewer\ndescription: Check risks\nversion: 1\n---\n\n# Goal\nUse evidence.",
    )
    assert (skill.name, skill.description, skill.version) == ("Reviewer", "Check risks", "1")
    assert skill.instructions == "# Goal\nUse evidence."


def test_filename_fallback_and_normalized_sha() -> None:
    first = parse_skill("my-skill.md", b"\r\n  # Goal\r\n  Help.  \r\n")
    second = parse_skill("renamed.md", b"# Goal\n  Help.")
    assert first.name == "my-skill"
    assert first.content_sha256 == second.content_sha256


@pytest.mark.parametrize(
    "content",
    [
        b"---\nname: [bad]\n---\ntext",
        b"---\n- item\n---\ntext",
        b"---\nname: ok\n---\n   ",
    ],
)
def test_invalid_skill_content_is_rejected(content: bytes) -> None:
    with pytest.raises(ValueError):
        parse_skill("skill.md", content)


@pytest.mark.parametrize(
    "filename,data", [("skill.txt", b"text"), ("skill.md", b"x" * (MAX_SKILL_BYTES + 1))]
)
def test_extension_and_size_limits(filename: str, data: bytes) -> None:
    with pytest.raises(ValueError):
        parse_skill(filename, data)


@pytest.mark.parametrize("field,limit", [("name", 120), ("description", 500), ("version", 50)])
def test_metadata_length_limits(field: str, limit: int) -> None:
    content = f"---\n{field}: {'x' * (limit + 1)}\n---\ntext".encode()
    with pytest.raises(ValueError):
        parse_skill("skill.md", content)


def test_instruction_limit_and_markdown_body_are_preserved() -> None:
    with pytest.raises(ValueError):
        parse_skill("skill.md", b"x" * 12001)
    body = b"# Heading\n- list: item\n```python\nprint('---')\n```"
    assert parse_skill("skill.md", body).instructions == body.decode()


def test_meaningful_content_or_metadata_changes_change_hash() -> None:
    first = parse_skill("a.md", b"---\nname: A\n---\nbody")
    second = parse_skill("a.md", b"---\nname: B\n---\nbody")
    third = parse_skill("a.md", b"---\nname: A\n---\nother")
    assert first.content_sha256 != second.content_sha256 != third.content_sha256
