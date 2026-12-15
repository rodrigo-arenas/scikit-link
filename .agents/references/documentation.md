## Documentation changes

- Follow the [Atlas latente visual identity](../../docs/content/development/visual-identity.md)
  for documentation, diagrams, and plotting functions. Reuse its artwork and
  semantic colors for tables, learned patterns, and the highlighted sample.
- The site is built with VitePress from `docs/`. `docs/site/` holds the landing
  page and the blog; `docs/content/` holds the versioned documentation.
- API reference pages under `docs/content/api/` are generated from docstrings by
  `docs/scripts/build_api.py` and are not committed. Edit the docstring or the
  generator and regenerate. Do not hand-edit generated pages or invent output.
- Versions are produced by building with `DOCS_VERSION` and deploying to a folder.
  Do not copy release folders by hand or hard-code a stable version or version list.
- Examples default to static databases without dates and must run as written.
  Output blocks come from `docs/scripts/check_examples.py --update`, never from
  hand edits; after a library change, rerun it and check numbers quoted in prose.
- Give pages `title` and `description` front matter and one H1. Use relative
  internal links. Public documentation is written in clear, active English.
- Search engines index the landing site (`docs/site/`) and one copy of the docs:
  `/dev/` until the first release, `/stable/` after it. Other versions stay
  crawlable and point there with `rel=canonical`; do not add `noindex` to them,
  and list only canonical pages in sitemaps. Open each page with a one or two
  sentence answer, in bold, to the question in its title.
- Keep the one-line description identical in the README, the landing page and
  the site configuration: "Machine learning on multiple related tables, with
  the scikit-learn API." Code in the README marked as planned must become a
  runnable example once the API exists.
- For site changes, regenerate the API pages and build the site. The build fails
  on dead internal links:

```powershell
uv run python docs/scripts/build_api.py
npm --prefix docs install
npm --prefix docs run docs:build:all
```
