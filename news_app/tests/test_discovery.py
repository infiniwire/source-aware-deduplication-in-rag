from unittest import TestCase
from unittest.mock import patch
from urllib.parse import urlencode

from articles import BING_NEWS, OUTLETS, discover, outlet_name


class OutletDiscoveryTests(TestCase):
    def test_outlet_aliases_match_only_their_own_domains(self):
        self.assertEqual(outlet_name("https://www.bbc.co.uk/news/article"), "BBC News")
        self.assertEqual(outlet_name("https://abcnews.go.com/Politics/article"), "ABC News")
        self.assertEqual(outlet_name("https://www.cbc.ca/news/canada/article"), "CBC News")
        self.assertEqual(outlet_name("https://www.ctvnews.ca/canada/article"), "CTV News")
        self.assertEqual(outlet_name("https://globalnews.ca/news/article/"), "Global News")
        self.assertEqual(outlet_name("https://vancouver.citynews.ca/article/"), "CityNews")
        self.assertIsNone(outlet_name("https://bbc.co.uk.example.org/news/article"))

    def test_each_outlet_gets_a_slot_before_repeated_results(self):
        bbc = "https://www.bbc.co.uk/news/articles/sea"
        npr = "https://www.npr.org/news/sea"
        feeds = {
            OUTLETS["BBC News"].feeds[0]: [
                ("Port approves new ferry service", bbc + "?at_campaign=rss", ""),
                ("Port adds another ferry", bbc + "-2", ""),
                ("Third ferry leaves port", bbc + "-3", ""),
                ("Ferry at the port", "https://unselected.example/sea", ""),
            ],
            OUTLETS["NPR"].feeds[0]: [("New ferry leaves port", npr, "")],
        }
        with patch("articles.feed_items", side_effect=feeds.get), patch(
            "articles.gdelt_search", return_value=([("Port approves ferry", bbc)], "")
        ):
            result = discover("port ferry", ["BBC News", "NPR", "PBS News"])
        self.assertEqual([url for _, url in result.links], [bbc, npr, bbc + "-2"])
        self.assertEqual(result.unavailable_outlets, frozenset({"PBS News"}))

    def test_news_search_fallback_finds_hyphenated_headlines_within_selected_outlets(self):
        article = "https://www.theguardian.com/technology/merger-talks"
        unrelated_outlet = "https://www.pbs.org/newshour/tesla-spacex-merger-talks"

        def rss_rows(url, params=None):
            if url != BING_NEWS:
                return []
            self.assertEqual(params["q"], "tesla merge spacex site:theguardian.com")
            return [
                ("Tesla-SpaceX merger talks end", "https://www.bing.com/news/apiclick.aspx?" + urlencode({"url": article}), ""),
                ("Tesla and SpaceX end merger talks", unrelated_outlet, ""),
            ]

        with patch("articles.feed_items", side_effect=rss_rows), patch(
            "articles.gdelt_search", return_value=([], "News index unavailable.")
        ):
            result = discover("Tesla will not merge into Spacex", ["The Guardian"])
        self.assertEqual(result.links, [("Tesla-SpaceX merger talks end", article)])
        self.assertIn("Bing News", result.detail)
