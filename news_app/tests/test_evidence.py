import json
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from articles import Article, ArticleError, fetch_public, normal_url, read_article
from evidence import Passage, evidence_pool, plan_evidence, select_evidence, source_groups, verify_citations


CLAIM = "Rivergate Airport will suspend all international flights starting Friday."
LEAD = (
    "Rivergate Airport will suspend all international flights starting Friday, "
    "according to an early notice circulated on Thursday. The early notice did not list "
    "an end date. Airport staff said another announcement was expected later that day."
)
UPDATE = (
    "On Thursday evening, Rivergate Airport corrected its earlier notice. Only flights "
    "to Alder City and Northport are suspended starting Friday. All other international "
    "flights will operate as scheduled. The correction applies to the same Friday schedule."
)


def fixture_articles():
    origin = "https://wire.example/rivergate-early-notice"
    articles = [
        Article(f"https://paper{i}.example/rivergate", "Early airport notice points to flight suspension",
                f"Example Paper {i}", "Thursday morning", "Example Wire", LEAD,
                canonical=origin, wire="Example Wire")
        for i in range(1, 4)
    ]
    articles.append(Article(
        "https://airport.example/updates/friday-schedule",
        "Correction to Friday international flight schedule", "Rivergate Airport",
        "Thursday evening", "Rivergate Airport Operations", UPDATE,
    ))
    return articles


class EvidenceTests(TestCase):
    def test_automatic_filter_uses_rewrites_with_another_source_available(self):
        original, copy, _, update = fixture_articles()
        rewritten = replace(copy, text=copy.text.replace("staff said", "staff stated"))
        groups = source_groups([original, rewritten, update])
        plan = plan_evidence(evidence_pool(groups, CLAIM))
        self.assertEqual(plan.mode, "dedup")
        self.assertEqual(plan.rewritten_count, 1)
        self.assertEqual(len(plan.all_passages), 3)
        self.assertEqual(len(plan.dedup_passages), 2)

        one_group = plan_evidence(evidence_pool(source_groups([original, rewritten]), CLAIM))
        self.assertEqual(one_group.mode, "all")

    def test_automatic_filter_keeps_exact_copies_for_the_first_check(self):
        plan = plan_evidence(evidence_pool(source_groups(fixture_articles()), CLAIM))
        self.assertEqual(plan.copied_count, 2)
        self.assertEqual(plan.mode, "all")
        self.assertEqual(len(plan.dedup_passages), 2)

    def test_three_copies_form_one_group(self):
        groups = source_groups(fixture_articles())
        self.assertEqual([len(group.articles) for group in groups], [3, 1])
        pool = evidence_pool(groups, CLAIM)
        self.assertEqual(len(select_evidence(pool, dedup=False)), 4)
        self.assertEqual(len(select_evidence(pool, dedup=True)), 2)

    def test_changed_number_survives_source_deduplication(self):
        article = fixture_articles()[0]
        common = "The airport confirmed the schedule. All other services will operate normally."
        passages = [
            Passage("E01", article, 1, f"The airport paused 2 routes. {common}"),
            Passage("E02", article, 1, f"The airport paused 9 routes. {common}"),
        ]
        self.assertEqual(len(select_evidence(passages, dedup=True)), 2)

    def test_only_verified_quotes_count(self):
        article = fixture_articles()[0]
        passage = Passage("E01", article, 1, article.text)
        output = {
            "citations": [
                {"id": "E02", "relation": "supports", "quote": article.text},
                {"id": "E01", "relation": "refutes", "quote": "This quote is not in the article."},
                {"id": "E01", "relation": "supports", "quote": article.text},
            ],
        }
        verdict = verify_citations(output, [passage])
        self.assertEqual(verdict.rejected_count, 2)
        self.assertEqual(verdict.label, "Supported by the articles")
        self.assertEqual(len(verdict.citations), 1)


class ArticleTests(TestCase):
    def test_local_and_special_addresses_are_not_fetched(self):
        for url in (
            "http://127.0.0.1", "http://localhost", "http://[::1]",
            "http://169.254.169.254", "http://example.com:1689", "file:///tmp/example",
        ):
            with self.subTest(url=url), self.assertRaises(ArticleError):
                fetch_public(url, check_robots=False)

    def test_url_cleanup_preserves_useful_parameters(self):
        self.assertEqual(
            normal_url("https://example.com/path?utm_source=x&edition=uk#top"),
            "https://example.com/path?edition=uk",
        )

    def test_page_title_is_extracted_for_a_pasted_url(self):
        url = "https://news.example/metro"
        headline = "County board approves weekend bus schedule"
        paragraphs = (
            "<p>The county board approved an expanded weekend bus schedule at its regular Monday meeting."
            " The transit authority will add two trips on the north route to improve access to the station.</p>"
            "<p>Officials said the expanded service will take effect in December after staff update the signs."
            " Riders should consult the official transit site for the updated timetable and route maps.</p>"
        )
        page = (
            '<html><head><title>' + headline + '</title>'
            '<meta property="og:title" content="' + headline + '">'
            '<meta property="article:published_time" content="2026-12-01T12:00:00Z">'
            '<link rel="canonical" href="' + url + '">'
            '</head><body><main><article><h1>' + headline + '</h1>'
            + paragraphs + '</article></main></body></html>'
        ).encode()
        with patch("articles.fetch_public", return_value=(url, 200, page)):
            article = read_article(url)
        self.assertEqual(article.title, headline)
        self.assertIn("expanded weekend bus schedule", article.text)

    def test_ctv_fallback_reads_public_structured_article_text(self):
        url = "https://www.ctvnews.ca/canada/article/transit-update/"
        headline = "Province funds an expanded bus route"
        metadata = {
            "@type": "NewsArticle",
            "headline": headline,
            "articleBody": (
                "Transit officials said expanded service will reach three towns by the summer. "
                "The new route will run every day and connect with the regional rail service. "
                "This report by The Canadian Press was first published on Monday."
            ),
            "datePublished": "2026-12-09T00:00:00Z",
            "isAccessibleForFree": True,
        }
        for public in (True, False):
            metadata["isAccessibleForFree"] = public
            page = (
                '<html><head><script type="application/ld+json">'
                + json.dumps(metadata) + "</script></head><body></body></html>"
            ).encode()
            with self.subTest(public=public), patch("articles.fetch_public", return_value=(url, 200, page)):
                article = read_article(url)
                if public:
                    self.assertEqual(article.title, headline)
                    self.assertEqual(article.date, "2026-12-09")
                    self.assertEqual(article.wire, "Canadian Press")
                    self.assertEqual(article.text, metadata["articleBody"])
                else:
                    self.assertEqual(article.text, "")
