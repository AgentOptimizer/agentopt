"""Link directly to the latest published post and keep the blog index as an archive."""
from mkdocs.plugins import event_priority
from mkdocs.structure.nav import Link


@event_priority(-80)
def on_nav(nav, config, **kwargs):
    # Material has already filtered drafts and assigned the final post URLs.
    # A pinned post may appear first even if it isn't the newest.
    blog = config.plugins["material/blog"].blog
    posts = sorted(blog.posts, key=lambda post: post.config.date.created, reverse=True)
    latest = posts[0] if posts else blog
    config.extra["previous_posts"] = {
        current.url: prior for current, prior in zip(posts, posts[1:])
    }
    config.extra["blog_url"] = latest.url
    config.extra["blog_filters"] = len(blog.posts) > 1

    # Only change the visible navigation. Links to /blog/ still list all posts.
    nav.items[nav.items.index(blog)] = Link("Blog", latest.url)
