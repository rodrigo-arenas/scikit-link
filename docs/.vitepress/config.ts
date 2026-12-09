import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, type DefaultTheme, type HeadConfig } from 'vitepress'
import llmstxt from 'vitepress-plugin-llms'
import { latestRelease, releaseVersions } from '../scripts/versions.mjs'

// One VitePress project, several builds. DOCS_VERSION selects what is built:
//   root    landing page and blog, from site/, published at /
//   dev     documentation of the main branch, from content/, published at /dev/
//   stable  documentation of the latest release, published at /stable/
//   X.Y     the same release, frozen at /X.Y/
const VERSION = process.env.DOCS_VERSION ?? 'dev'
const IS_ROOT = VERSION === 'root'
const IS_PREVIEW = process.argv.includes('preview')
const SITE = (process.env.DOCS_SITE_URL ?? 'https://scikit-link.rodrigo-arenas.com').replace(/\/$/, '')
const BASE = IS_ROOT ? '/' : `/${VERSION}/`
const REPOSITORY = 'https://github.com/rodrigo-arenas/scikit-link'
const DESCRIPTION = 'Machine learning on multiple related tables, with the scikit-learn API.'
const GA_TAG = process.env.GOOGLE_ANALYTICS_TAG
const DOCS_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..')

const released = releaseVersions()
// Until the first release exists, "the docs" are the development docs.
const DOCS_HOME = `${SITE}/${released.length ? 'stable' : 'dev'}/`
// One copy of each docs page is canonical: the stable docs, or the development
// docs until the first release. Other copies stay crawlable, with no noindex, and
// point search engines at that copy with rel=canonical. A noindex on them can
// make a search engine drop the page it would have chosen as canonical.
const CANONICAL_BASE = IS_ROOT ? '/' : released.length ? '/stable/' : '/dev/'
// Only canonical builds go into a sitemap.
const IN_SITEMAP = IS_ROOT || BASE === CANONICAL_BASE

// Links to another build are full URLs opened in the same tab: the client router
// only knows the pages of its own build.
const crossLink = (text: string, link: string) => ({ text, link, target: '_self', rel: '', noIcon: true })

// Blog posts dated after the day of the build stay out of the site until a
// build on or after that date, such as the one that follows a release.
function scheduledPosts(): string[] {
  const directory = join(DOCS_ROOT, 'site', 'blog')
  const today = new Date().toISOString().slice(0, 10)
  return readdirSync(directory)
    .filter((file) => file.endsWith('.md'))
    .filter((file) => {
      const date = /^date:\s*["']?(\d{4}-\d{2}-\d{2})/m.exec(readFileSync(join(directory, file), 'utf-8'))
      return date !== null && date[1] > today
    })
    .map((file) => `blog/${file}`)
}

function apiSidebarItems(): DefaultTheme.SidebarItem[] {
  const directory = join(DOCS_ROOT, 'content', 'api')
  if (!existsSync(directory)) return []
  return readdirSync(directory)
    .filter((file) => file.startsWith('sklink') && file.endsWith('.md'))
    .sort()
    .map((file) => file.replace(/\.md$/, ''))
    .map((name) => ({ text: name, link: `/api/${name}` }))
}

const docsSidebar: DefaultTheme.SidebarItem[] = [
  {
    text: 'Getting started',
    items: [
      { text: 'Overview', link: '/' },
      { text: 'Installation', link: '/getting-started/installation' },
      { text: 'Quickstart', link: '/getting-started/quickstart' },
      { text: 'Core concepts', link: '/getting-started/concepts' },
      { text: 'Common errors', link: '/getting-started/troubleshooting' },
      { text: 'Choose a tutorial', link: '/tutorials/' },
    ],
  },
  {
    text: 'Build a model',
    items: [
      { text: 'Describe your database', link: '/tutorials/describe-your-database' },
      { text: 'Your own data: X and y', link: '/tutorials/your-own-data' },
      { text: 'Features for a pipeline', link: '/tutorials/relational-features' },
      { text: 'Relational decision trees', link: '/tutorials/relational-decision-trees' },
      { text: 'Relational random forests', link: '/tutorials/relational-random-forests' },
      { text: 'Relational gradient boosting', link: '/tutorials/relational-gradient-boosting' },
      { text: 'Cluster entities', link: '/tutorials/clustering' },
      { text: 'Find unusual entities', link: '/tutorials/anomaly-detection' },
    ],
  },
  {
    text: 'Evaluate and interpret',
    items: [
      { text: 'Model selection', link: '/tutorials/model-selection' },
      { text: 'Time and cutoffs', link: '/tutorials/time-and-cutoffs' },
      { text: 'Explain a prediction', link: '/tutorials/inspect-and-explain' },
      { text: 'Plot a model', link: '/tutorials/plotting' },
    ],
  },
  {
    text: 'Deploy and extend',
    items: [
      { text: 'Save and deploy', link: '/tutorials/save-and-deploy' },
      { text: 'Custom primitives', link: '/tutorials/custom-primitives' },
    ],
  },
  {
    text: 'Case studies',
    items: [
      { text: 'All case studies', link: '/case-studies/' },
      { text: 'Churn, end to end', link: '/case-studies/subscription-churn' },
      { text: 'scikit-learn toolbox', link: '/case-studies/scikit-learn-toolbox' },
      { text: 'Forecasts with intervals', link: '/case-studies/machine-condition-intervals' },
      { text: 'Segments and anomalies', link: '/case-studies/segment-and-flag-accounts' },
    ],
  },
  {
    text: 'Cookbook',
    collapsed: false,
    items: [
      { text: 'All recipes', link: '/cookbook/' },
      { text: 'Loading data', link: '/cookbook/loading-data' },
      { text: 'Pipelines', link: '/cookbook/pipelines' },
      { text: 'Evaluation and tuning', link: '/cookbook/evaluation' },
      { text: 'Interpretation', link: '/cookbook/interpretation' },
      { text: 'Other libraries', link: '/cookbook/ecosystem' },
      { text: 'Fit faster', link: '/cookbook/performance' },
    ],
  },
  {
    text: 'Guides',
    items: [
      { text: 'Tune models: where to start', link: '/guides/tuning' },
      { text: 'Tune trees and forests', link: '/guides/tune-trees-and-forests' },
      { text: 'Tune gradient boosting', link: '/guides/tune-gradient-boosting' },
      { text: 'Use with scikit-learn', link: '/guides/scikit-learn' },
      { text: 'Migrate from Featuretools', link: '/guides/migrate-from-featuretools' },
    ],
  },
  {
    text: 'API reference',
    collapsed: true,
    items: [{ text: 'Reference overview', link: '/api/' }, ...apiSidebarItems()],
  },
  {
    text: 'Development',
    items: [
      { text: 'Contributing', link: '/development/contributing' },
      { text: 'Visual identity', link: '/development/visual-identity' },
    ],
  },
  { text: 'Release notes', link: '/release-notes' },
]

const analyticsHead: HeadConfig[] = GA_TAG
  ? [
      ['script', { async: '', src: `https://www.googletagmanager.com/gtag/js?id=${GA_TAG}` }],
      [
        'script',
        {},
        `window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}gtag('js',new Date());gtag('config','${GA_TAG}');`,
      ],
    ]
  : []

// What an assistant should know first about the project (llms.txt).
const LLMS_DETAILS = [
  'scikit-link (import sklink) is an open-source Python library, MIT licensed, for machine learning',
  'when the data is in several tables linked by keys, such as customers, orders and products. It follows the',
  'scikit-learn API: RelationalFeaturizer turns related tables into columns for any estimator, and',
  'RelationalDecisionTreeClassifier/Regressor, RelationalRandomForestClassifier/Regressor and',
  'RelationalGradientBoostingClassifier/Regressor learn aggregates and conditions on the related rows while they',
  'fit, such as count(orders[type == "express"]). RelationalKMeans and RelationalClusteringTree group entities',
  'without labels, and RelationalIsolationForest finds unusual ones. TransformedTablesEstimator fits',
  'scikit-learn transformers, such as TfidfVectorizer, on the related tables. sklink.inspection explains',
  'models by table and expression, and per sample. Per-sample cutoff',
  'dates and TemporalCutoffSplit prevent leakage from future rows. It runs on CPU with NumPy, without a GPU or',
  'a database server, and is an alternative to Featuretools deep feature synthesis that fits inside cross-validation.',
  `Install with pip install scikit-link. Source: ${REPOSITORY}`,
].join(' ')
const LATEST = latestRelease() // such as '0.1.0', or undefined before the first release
const PYPI = 'https://pypi.org/project/scikit-link/'
const AUTHOR = { '@type': 'Person', name: 'Rodrigo Arenas', url: 'https://rodrigo-arenas.com' }
// The project itself, for search engines and assistants: on the home page only.
const softwareJsonLd = {
  '@context': 'https://schema.org',
  '@graph': [
    {
      '@type': 'WebSite',
      '@id': `${SITE}/#website`,
      name: 'scikit-link',
      url: `${SITE}/`,
      description: DESCRIPTION,
      inLanguage: 'en',
      publisher: AUTHOR,
    },
    {
      '@type': ['SoftwareApplication', 'SoftwareSourceCode'],
      '@id': `${SITE}/#software`,
      name: 'scikit-link',
      alternateName: 'sklink',
      description: DESCRIPTION,
      url: `${SITE}/`,
      codeRepository: REPOSITORY,
      programmingLanguage: 'Python',
      runtimePlatform: 'Python 3',
      applicationCategory: 'DeveloperApplication',
      applicationSubCategory: 'Machine learning library',
      operatingSystem: 'Windows, macOS, Linux',
      isAccessibleForFree: true,
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
      ...(LATEST
        ? { softwareVersion: LATEST, version: LATEST, downloadUrl: PYPI, installUrl: PYPI, sameAs: [REPOSITORY, PYPI] }
        : { sameAs: [REPOSITORY] }),
      documentation: DOCS_HOME,
      license: 'https://opensource.org/license/mit',
      author: AUTHOR,
      keywords: [
        'relational machine learning',
        'multi-table machine learning',
        'scikit-learn',
        'feature engineering',
        'deep feature synthesis',
        'relational decision tree',
        'automated feature engineering',
        'featuretools alternative',
      ].join(', '),
    },
  ],
}

// A page with `faq: true` is a list of questions, one per h2, each answered by
// the text that follows it: the same text goes into FAQPage structured data.
function plainText(html: string) {
  return html
    .replace(/<a [^>]*class="header-anchor"[^>]*>.*?<\/a>/g, '')
    .replace(/<button[^>]*>.*?<\/button>|<span class="lang">.*?<\/span>/g, '')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&#39;/g, "'")
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/\u200B/g, '')
    .replace(/\s+/g, ' ')
    .replace(/ ([,.:;?!)])/g, '$1')
    .trim()
}

function faqJsonLd(html: string) {
  // The page body ends where the theme's footer starts.
  const body = html.split(/<footer|class="VPDocFooter/)[0]
  const sections = body.split(/<h2[\s>]/).slice(1)
  return {
    '@context': 'https://schema.org',
    '@type': 'FAQPage',
    mainEntity: sections.map((section) => {
      const [heading, answer] = section.split(/<\/h2>/)
      return {
        '@type': 'Question',
        name: plainText(`<h2 ${heading}`),
        acceptedAnswer: { '@type': 'Answer', text: plainText(answer ?? '') },
      }
    }),
  }
}

function pageTitle(title: string, suffix: string) {
  return /scikit-link/i.test(title) || (title + suffix).length > 60 ? title : title + suffix
}

function pagePath(relativePath: string) {
  return relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')
}

const SECTION_NAMES: Record<string, string> = {
  'getting-started': 'Getting started',
  tutorials: 'Tutorials',
  cookbook: 'Cookbook',
  api: 'API reference',
  development: 'Development',
  blog: 'Blog',
  compare: 'Compare',
}

// Structured data for search engines and assistants: a BlogPosting for each post,
// a TechArticle for each documentation page, and the breadcrumb that leads to it.
function isBlogPost(path: string) {
  return IS_ROOT && path.startsWith('blog/') && path !== 'blog/'
}

function isoDate(value: unknown) {
  return value ? new Date(value as string | number).toISOString().slice(0, 10) : undefined
}

function articleJsonLd(
  pageData: { title: string; description: string; frontmatter: Record<string, any>; lastUpdated?: number },
  path: string,
) {
  if (!path || pageData.frontmatter.layout === 'home') return undefined
  const url = `${SITE}${CANONICAL_BASE}${path}`
  const segments = path.split('/').filter(Boolean)
  const section = segments.length > 1 || path.endsWith('/') ? segments[0] : undefined
  const crumbs = [{ name: IS_ROOT ? 'scikit-link' : 'Documentation', url: `${SITE}${CANONICAL_BASE}` }]
  // Only sections with an index page get a crumb of their own.
  const sectionIndex = section && join(DOCS_ROOT, IS_ROOT ? 'site' : 'content', section, 'index.md')
  if (section && SECTION_NAMES[section] && path !== `${section}/` && existsSync(sectionIndex as string)) {
    crumbs.push({ name: SECTION_NAMES[section], url: `${SITE}${CANONICAL_BASE}${section}/` })
  }
  crumbs.push({ name: pageData.title, url })
  const isPost = isBlogPost(path)
  const date = isoDate(pageData.frontmatter.date)
  const modified = isoDate(pageData.lastUpdated)
  const article = {
    '@type': isPost ? 'BlogPosting' : 'TechArticle',
    headline: pageData.title,
    description: pageData.description || DESCRIPTION,
    url,
    mainEntityOfPage: url,
    inLanguage: 'en',
    author: { '@type': 'Person', name: 'Rodrigo Arenas', url: 'https://rodrigo-arenas.com' },
    publisher: { '@type': 'Person', name: 'Rodrigo Arenas' },
    about: { '@type': 'SoftwareSourceCode', name: 'scikit-link', codeRepository: REPOSITORY, programmingLanguage: 'Python' },
    ...(date ? { datePublished: date } : {}),
    ...(modified ? { dateModified: modified } : {}),
  }
  const breadcrumb = {
    '@type': 'BreadcrumbList',
    itemListElement: crumbs.map((crumb, index) => ({
      '@type': 'ListItem',
      position: index + 1,
      name: crumb.name,
      item: crumb.url,
    })),
  }
  return { '@context': 'https://schema.org', '@graph': [article, breadcrumb] }
}

export default defineConfig({
  lang: 'en-US',
  // Light by default; the switch in the nav still offers dark. VitePress types
  // only list 'dark' as an initial value, but the runtime accepts 'light'.
  appearance: { initialValue: 'light' as 'dark' },
  title: 'scikit-link',
  // The canonical copy carries the plain brand; other versions name themselves.
  titleTemplate: IN_SITEMAP ? ':title | scikit-link' : `:title | scikit-link ${VERSION}`,
  description: DESCRIPTION,
  base: BASE,
  srcDir: IS_ROOT ? 'site' : 'content',
  srcExclude: IS_ROOT ? scheduledPosts() : [],
  // `preview` serves the assembled site (see scripts/site.mjs).
  outDir: join('.vitepress', 'dist', IS_PREVIEW ? '_site' : VERSION),
  cleanUrls: true,
  lastUpdated: true,
  sitemap: IN_SITEMAP ? { hostname: `${SITE}${BASE}` } : undefined,
  // Doctest sessions in docstrings are fenced as `pycon`.
  markdown: { languageAlias: { pycon: 'python' } },

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${BASE}brand/atlas-mark.svg` }],
    ['meta', { name: 'theme-color', content: '#ffffff', media: '(prefers-color-scheme: light)' }],
    ['meta', { name: 'theme-color', content: '#212127', media: '(prefers-color-scheme: dark)' }],
    ['meta', { property: 'og:site_name', content: 'scikit-link' }],
    ['meta', { property: 'og:image', content: `${SITE}/brand/social-card.png` }],
    ['meta', { property: 'og:image:width', content: '1200' }],
    ['meta', { property: 'og:image:height', content: '630' }],
    ['meta', { property: 'og:image:alt', content: 'scikit-link: machine learning on multiple related tables, with the scikit-learn API.' }],
    ['meta', { name: 'twitter:card', content: 'summary_large_image' }],
    // The development banner is known at build time: reserve its space before paint.
    ...(VERSION === 'dev'
      ? ([['script', {}, "document.documentElement.classList.add('has-version-banner')"]] as HeadConfig[])
      : []),
    ...analyticsHead,
  ],

  transformHead({ pageData, content }) {
    if (pageData.isNotFound) return [['meta', { name: 'robots', content: 'noindex' }]]
    const path = pagePath(pageData.relativePath)
    const title = pageData.title ? pageTitle(pageData.title, ' | scikit-link') : 'scikit-link'
    const head: HeadConfig[] = [
      ['link', { rel: 'canonical', href: `${SITE}${CANONICAL_BASE}${path}` }],
      ['meta', { property: 'og:url', content: `${SITE}${CANONICAL_BASE}${path}` }],
      ['meta', { property: 'og:type', content: isBlogPost(path) ? 'article' : 'website' }],
      ['meta', { property: 'og:title', content: title }],
      ['meta', { property: 'og:description', content: pageData.description || DESCRIPTION }],
    ]
    const jsonLd = articleJsonLd(pageData, path)
    if (jsonLd) head.push(['script', { type: 'application/ld+json' }, JSON.stringify(jsonLd)])
    if (pageData.frontmatter.faq) head.push(['script', { type: 'application/ld+json' }, JSON.stringify(faqJsonLd(content))])
    if (IS_ROOT && path === '') head.push(['script', { type: 'application/ld+json' }, JSON.stringify(softwareJsonLd)])
    return head
  },

  // Search results cut titles near 60 characters: a title that already names
  // the project, or that would pass 60 with the suffix, goes without it.
  transformPageData(pageData) {
    const suffix = IN_SITEMAP ? ' | scikit-link' : ` | scikit-link ${VERSION}`
    if (pageData.title && pageData.titleTemplate === undefined && pageTitle(pageData.title, suffix) === pageData.title) {
      pageData.titleTemplate = false
    }
  },

  themeConfig: {
    docsHome: DOCS_HOME,
    // Static light and dark variants: an <img> SVG follows the system theme,
    // not the theme chosen on the site.
    logo: { light: '/brand/atlas-mark-light.svg', dark: '/brand/atlas-mark-dark.svg' },
    siteTitle: 'scikit-link',
    nav: IS_ROOT
      ? [
          crossLink('Documentation', DOCS_HOME),
          { text: 'Relational ML', link: '/relational-machine-learning' },
          { text: 'Compare', link: '/compare/', activeMatch: '/compare/' },
          { text: 'Benchmarks', link: '/benchmarks' },
          { text: 'Roadmap', link: '/roadmap' },
          { text: 'FAQ', link: '/faq' },
          { text: 'Blog', link: '/blog/' },
        ]
      : [
          { text: 'Get started', link: '/getting-started/quickstart', activeMatch: '/getting-started/' },
          { text: 'Tutorials', link: '/tutorials/', activeMatch: '/tutorials/' },
          { text: 'Case studies', link: '/case-studies/', activeMatch: '/case-studies/' },
          { text: 'Cookbook', link: '/cookbook/', activeMatch: '/cookbook/' },
          { text: 'API', link: '/api/', activeMatch: '/api/' },
          {
            text: 'Project',
            items: [
              { text: 'Release notes', link: '/release-notes' },
              crossLink('Compare', `${SITE}/compare/`),
              crossLink('Benchmarks', `${SITE}/benchmarks`),
              crossLink('Roadmap', `${SITE}/roadmap`),
              crossLink('Blog', `${SITE}/blog/`),
            ],
          },
        ],
    sidebar: IS_ROOT ? undefined : docsSidebar,
    socialLinks: [{ icon: 'github', link: REPOSITORY }],
    search: { provider: 'local' },
    outline: { level: [2, 3], label: 'On this page' },
    // The outline lives in the collapsible "On this page" bar under the nav at
    // every width, so the text gets the room of the right column.
    aside: false,
    editLink: {
      pattern: `${REPOSITORY}/edit/main/docs/${IS_ROOT ? 'site' : 'content'}/:path`,
      text: 'Edit this page on GitHub',
    },
    footer: {
      message: 'Released under the MIT License.',
      copyright:
        'Copyright © 2026 <a href="https://www.rodrigo-arenas.com/">Rodrigo Arenas</a> · ' +
        '<a href="https://www.rodrigo-arenas.com/en/projects/scikit-link/">About this project</a>',
    },
  },

  vite: {
    define: {
      __DOCS_VERSION__: JSON.stringify(VERSION),
      __SITE_URL__: JSON.stringify(SITE),
      __RELEASED__: JSON.stringify(released),
    },
    // llms.txt and llms-full.txt for assistants that read the site: the landing
    // site with its tutorial posts, the stable docs, and the development docs
    // until a release exists.
    plugins: IS_ROOT || VERSION === 'stable' || (VERSION === 'dev' && !released.length)
      ? [
          llmstxt({
            excludeBlog: !IS_ROOT,
            title: IS_ROOT ? 'scikit-link' : 'scikit-link documentation',
            description: DESCRIPTION,
            details: LLMS_DETAILS,
            customLLMsTxtTemplate: IS_ROOT
              ? `# {title}\n\n{description}\n\n{details}\n\n## Documentation\n\n- [Documentation index](${DOCS_HOME}llms.txt): every page of the user guide and API reference\n- [Full documentation](${DOCS_HOME}llms-full.txt): all documentation pages in one file\n\n## Site\n\n{toc}`
              : '# {title}\n\n{description}\n\n{details}\n\n## Pages\n\n{toc}',
          }),
        ]
      : [],
  },
})
