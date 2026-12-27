"""Keep generated blog views available at existing URLs without redundant menus."""
from mkdocs.plugins import event_priority


@event_priority(-80)
def on_nav(nav, config, **kwargs):
    blog = config.plugins["material/blog"].blog
    config.extra["blog_filters"] = len(blog.posts) > 1
    if config.extra["blog_filters"]:
        return
    # Archive and category pages currently list the same single indexed post.
    siblings = blog.parent.children
    siblings[:] = [item for item in siblings if not (
        item.is_section and all(child in blog.views for child in item.children)
    )]
    # Preserve the generated pages, but skip them in the previous/next links.
    following = blog.next_page
    while following in blog.views:
        following = following.next_page
    for view in blog.views:
        view.previous_page, view.next_page = blog, following
    blog.next_page = following
    if following:
        following.previous_page = blog
