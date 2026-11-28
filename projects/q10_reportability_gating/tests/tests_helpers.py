from conftest import LENS_PROMPTS


def fake_wikitext(n):
    """Stand-in for jlens.examples.load_wikitext_prompts in CPU tests."""
    return (LENS_PROMPTS * n)[:n]
