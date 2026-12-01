import pytest

from add_merges import (
    dump_tiktoken_bpe,
    load_expand_vocab,
    load_tiktoken_bpe,
    make_new_merges_by_bpe,
)


def test_leading_space_is_part_of_the_token(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_bytes(b" qwenlexeme\t20\r\nqwenlexeme\t1\r\n qwenlexeme\t3")

    assert load_expand_vocab(vocab) == {" qwenlexeme": 23, "qwenlexeme": 1}


def test_missing_token_is_rejected(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\t20\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_expand_vocab(vocab)


def test_existing_bare_token_allows_space_prefixed_merge(tmp_path):
    base = tmp_path / "base.tiktoken"
    extra = tmp_path / "extra.tiktoken"
    words = tmp_path / "words.tsv"
    dump_tiktoken_bpe({b"a": 0, b" ": 1}, base)
    words.write_text(" a\t10\n", encoding="utf-8")

    make_new_merges_by_bpe(base, extra, words, start_id=2)

    assert load_tiktoken_bpe(extra) == {b" a": 2}
