"""Check the Blog destination without hardcoding a post slug or release date."""
from datetime import date
from types import SimpleNamespace

import pytest

from scripts.configure_explorer import on_page_content


@pytest.mark.parametrize("directory_urls", [True, False])
@pytest.mark.parametrize("has_posts", [True, False])
def test_blog_shortcuts_follow_publication_date(directory_urls, has_posts):
    pytest.importorskip("mkdocs")
    from scripts.research_navigation import on_nav

    def post(slug, day):
        path = f"blog/{slug}" + ("/" if directory_urls else ".html")
        dates = SimpleNamespace(created=date(2026, 3, day))
        return SimpleNamespace(url=path, config=SimpleNamespace(date=dates))

    # Material places pinned posts first, even when another post is newer.
    posts = [post("pinned", 1), post("new", 3), post("older", 2)] if has_posts else []
    archive = "blog/" if directory_urls else "blog/index.html"
    blog = SimpleNamespace(url=archive, posts=posts)
    config = SimpleNamespace(plugins={"material/blog": SimpleNamespace(blog=blog)},
                             use_directory_urls=directory_urls, extra={})
    nav = SimpleNamespace(items=[blog])
    on_nav(nav, config)
    expected = posts[1].url if posts else archive
    assert nav.items[0].title == "Blog"
    assert nav.items[0].url == expected
    assert blog.url == archive
    if posts:
        assert config.extra["previous_posts"] == {posts[1].url: posts[2], posts[2].url: posts[0]}
    page = SimpleNamespace(file=SimpleNamespace(src_uri="index.md"))
    html = on_page_content('<a href="blog/">Blog</a>', page, config)
    assert html == f'<a href="{expected}">Blog</a>'
