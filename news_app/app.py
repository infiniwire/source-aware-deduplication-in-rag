"""Streamlit entry point for the news evidence checker."""

from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from articles import OUTLETS, ArticleError, Cache, collect_articles, discover, normal_url, outlet_name
from evidence import ModelError, evidence_pool, judge, plan_evidence, select_evidence, source_groups

HERE = Path(__file__).resolve().parent
SUPPORT_MARK = ("supported", "✓")
REFUTE_MARK = ("contradicted", "✕")
FINDING_MARKS = {
    "Supported by the articles": SUPPORT_MARK,
    "Contradicted by the articles": REFUTE_MARK,
}

st.set_page_config(page_title="News Check", layout="wide")
st.html(HERE / "styles.css")
st.html('<div class="news-title"><h1>News Check</h1></div>')


@st.cache_resource
def evidence_cache():
    return Cache(HERE / ".runtime" / "evidence.sqlite3")


def read_sources(entry, extra, search_phrase, outlets):
    cache = evidence_cache()
    parts = urlsplit(entry)
    manual_urls = [line.strip() for line in extra.splitlines() if line.strip()][:10]
    candidate_links = [("", normal_url(link)) for link in manual_urls]
    claim = entry
    seed = None
    if parts.scheme.lower() in {"http", "https"}:
        seed = cache.article(normal_url(entry))
        if seed.title == seed.publisher and not search_phrase:
            raise ArticleError("The article headline could not be read. Enter a claim in Search terms.")
        claim = seed.title if seed.title != seed.publisher else search_phrase
    checked = discover(search_phrase or claim, outlets) if outlets else None
    if checked:
        candidate_links.extend(checked.links)
    if seed:
        candidate_links.insert(0, (seed.title, seed.url))

    articles = collect_articles(candidate_links, cache.article, limit=len(candidate_links))
    return claim, search_phrase or claim, articles, checked


def article_link(url, label):
    return f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{escape(label)}</a>'


def publication(article):
    return outlet_name(article.url) or article.publisher


def finding_icon(mark):
    style, symbol = mark
    return f'<span class="finding-mark {style}" aria-hidden="true">{symbol}</span>'


def evidence_view(result):
    mark = FINDING_MARKS.get(result.label)
    icon = finding_icon(mark) if mark else ""
    st.html(f'<p class="finding">{icon}<span>{escape(result.label)}</span></p>')
    if result.label == "Insufficient evidence":
        st.caption("The articles did not yield a quote that supports or contradicts the claim.")
    if result.rejected_count:
        st.caption(f"Unverified quotes omitted ({result.rejected_count}).")
    for citation in result.citations:
        relation, mark = (
            ("Supports the claim", SUPPORT_MARK) if citation.relation == "supports"
            else ("Contradicts the claim", REFUTE_MARK)
        )
        source = citation.passage.article
        publisher = article_link(source.url, publication(source))
        date = f" · {escape(source.date)}" if source.date else ""
        st.html(
            f'<div class="citation"><p class="byline">{finding_icon(mark)}<strong>{relation}</strong>'
            f' · {publisher}{date} · Group {citation.passage.group}</p>'
            f'<blockquote>“{escape(citation.quote)}”</blockquote></div>'
        )
    if result.model:
        st.caption(f"Qwen reviewed {result.input_count} article excerpts.")


def source_view(article, *, group=None):
    title = article_link(article.url, article.title)
    group_label = f"Group {group}" if group is not None else ""
    credit = article.author or article.wire
    byline = " · ".join(filter(None, (publication(article), article.date, credit, group_label)))
    st.html(f'<div class="source-item"><p>{title}</p><p class="byline">{escape(byline)}</p></div>')


def run_judge(current, mode):
    plan = current["plan"]
    passages = plan.dedup_passages if mode == "dedup" else plan.all_passages
    try:
        current[mode] = judge(current["claim"], passages, evidence_cache())
        current.pop(f"{mode}_error", None)
    except ModelError as error:
        current[f"{mode}_error"] = str(error)


def new_check(claim, search_claim, articles, lookup, outlets):
    groups = source_groups(articles)
    pool = evidence_pool(groups, search_claim)
    plan = plan_evidence(pool)
    check = {
        "claim": claim, "articles": articles, "groups": groups,
        "plan": plan,
        "lookup": lookup, "outlets": outlets,
        "pool": pool, "outlet_checks": {}, "outlet_errors": {},
    }
    if not articles:
        check["all_error"] = "No matching articles in the selected outlets. You can add article links under Search options."
    else:
        run_judge(check, plan.mode)
    return check


def selection_view(plan):
    if plan.mode == "dedup":
        st.markdown(":material/filter_alt: **Filter used**")
        reason = "Related articles repeat evidence in slightly different words."
    else:
        st.markdown(":material/filter_alt_off: **Filter skipped**")
        reason = ""
        if plan.rewritten_count:
            reason = "The available evidence comes from one source group."
        elif plan.copied_count:
            reason = "The detected repeats use the same wording."

    rows = (
        ("Before filtering", len(plan.all_passages), plan.mode == "all"),
        ("After filtering", len(plan.dedup_passages), plan.mode == "dedup"),
    )
    largest = max(count for _, count, _ in rows)
    bars = []
    for label, count, selected in rows:
        row_class = "excerpt-row selected" if selected else "excerpt-row"
        used = "Used" if selected else ""
        bars.append(
            f'<div class="{row_class}"><span>{label}</span>'
            f'<span class="track" aria-hidden="true"><span class="bar" style="width:{100 * count / largest:.1f}%"></span></span>'
            f'<span class="value">{count}</span><span>{used}</span></div>'
        )
    reason_html = f'<p class="selection-reason">{reason}</p>' if reason else ""
    st.html(
        '<figure class="excerpt-chart"><figcaption>Article excerpts</figcaption>'
        + "".join(bars) + reason_html + "</figure>"
    )


def comparison_view(current):
    plan = current["plan"]
    first = plan.mode
    other = "all" if first == "dedup" else "dedup"
    if first not in current or not plan.all_passages:
        return
    same_input = plan.all_passages == plan.dedup_passages
    slot = st.empty()
    if other not in current and slot.button("Compare before and after deduplication", key="compare"):
        if same_input:
            current[other] = current[first]
        else:
            with st.spinner("Checking the claim with the alternate evidence set…"):
                run_judge(current, other)
        if other in current:
            slot.empty()
    if f"{other}_error" in current:
        st.warning(current[f"{other}_error"])
    if other in current:
        with st.expander("Deduplication comparison", expanded=True):
            if same_input:
                st.caption("Both methods selected the same excerpts.")
                return
            before, after = st.columns(2, gap="medium")
            for column, mode, heading in (
                (before, "all", "Before deduplication"), (after, "dedup", "After deduplication"),
            ):
                with column:
                    st.markdown(f"**{heading}**")
                    evidence_view(current[mode])

            filtered_ids = {passage.id for passage in plan.dedup_passages}
            removed = [passage for passage in plan.all_passages if passage.id not in filtered_ids]
            if removed:
                st.markdown(f"**Excerpts removed from the model input ({len(removed)})**")
                for passage in removed:
                    source = article_link(passage.article.url, publication(passage.article))
                    st.html(
                        f'<div class="citation"><p class="byline">{escape(passage.id)} · '
                        f'{source} · Group {passage.group}</p>'
                        f'<blockquote>{escape(passage.text)}</blockquote></div>'
                    )


def outlet_coverage(current):
    st.subheader("Coverage by outlet")
    st.caption("Compare the articles found for this check. A group number shared by two outlets indicates a likely common source.")
    by_outlet = {name: [] for name in current["outlets"]}
    for article in current["articles"]:
        by_outlet.setdefault(publication(article), []).append(article)
    if not by_outlet:
        st.caption("No articles to compare.")
        return

    group_by_url = {
        article.url: number
        for number, group in enumerate(current["groups"], 1) for article in group.articles
    }
    checks = current["outlet_checks"]
    errors = current["outlet_errors"]
    pending = {
        name for name, articles in by_outlet.items()
        if name not in checks and any(article.text for article in articles)
    }
    button = st.empty()
    if pending and button.button("Check each outlet’s evidence", key="check_outlets"):
        cache = evidence_cache()
        with st.spinner("Checking the same claim against each outlet’s articles…"):
            for name in by_outlet:
                if name not in pending:
                    continue
                pool = [p for p in current["pool"] if publication(p.article) == name]
                passages = select_evidence(pool, dedup=True, limit=6, max_chars=3900)
                try:
                    checks[name] = judge(current["claim"], passages, cache)
                    errors.pop(name, None)
                except ModelError as error:
                    errors[name] = str(error)
        if pending.issubset(checks):
            button.empty()

    search = current["lookup"]
    for name, articles in by_outlet.items():
        readable = sum(bool(article.text) for article in articles)
        if not articles:
            count = "No match found"
            if search and name in search.unavailable_outlets:
                count = "Feed unavailable · no match found"
        elif readable == 0:
            count = "Article text unavailable"
        else:
            count = f"{readable} of {len(articles)} articles read"
        if name in checks:
            count = f"{count} · {checks[name].label}"
        with st.expander(f"{name} · {count}", expanded=bool(readable)):
            for article in articles:
                source_view(article, group=group_by_url.get(article.url))
                if not article.text:
                    st.caption(article.status)
            if name in checks:
                evidence_view(checks[name])
            if name in errors:
                st.warning(errors[name])


with st.form("check_news", border=False, enter_to_submit=True):
    field, action = st.columns([5, 1], vertical_alignment="bottom")
    with field:
        entry = st.text_input("Claim or article URL", max_chars=1000)
    with action:
        submitted = st.form_submit_button("Check", type="primary", width="stretch")
    with st.expander("Search options"):
        selected_outlets = st.multiselect("Outlets to search", list(OUTLETS), default=list(OUTLETS))
        extra = st.text_area("Article links (one per line)", max_chars=5000)
        search_phrase = st.text_input(
            "Search terms", max_chars=160,
            help="Use key names or places to narrow the search.",
        )

if submitted:
    entry, extra, search_phrase = entry.strip(), extra.strip(), search_phrase.strip()
    if not (entry or (extra and search_phrase)):
        st.warning("Enter a claim or article URL.")
    else:
        placeholder = st.empty()
        try:
            with placeholder.status("Reading articles", expanded=False) as progress:
                claim, search_claim, articles, found = read_sources(
                    entry or search_phrase, extra, search_phrase, selected_outlets,
                )
                progress.update(label="Checking the claim against the articles")
                st.session_state.check = new_check(
                    claim, search_claim, articles, found, selected_outlets,
                )
                st.session_state.result_tab = "Overview"
            placeholder.empty()
        except (ArticleError, ValueError) as error:
            st.session_state.pop("check", None)
            st.error(str(error))

current = st.session_state.get("check")
if current:
    st.html(
        '<div class="checked-claim"><p>Claim checked</p>'
        f'<h2>{escape(current["claim"])}</h2></div>'
    )
    search = current["lookup"]
    if search and search.detail:
        st.caption(search.detail)
    overview, coverage = st.tabs(
        ["Overview", "By outlet"], key="result_tab", on_change="rerun",
    )
    with coverage:
        outlet_coverage(current)
    with overview:
        left, right = st.columns([1.65, 1], gap="large")
        with left:
            st.subheader("Evidence")
            plan = current["plan"]
            mode = plan.mode
            if f"{mode}_error" in current:
                st.warning(current[f"{mode}_error"])
                if plan.all_passages and st.button("Retry with these articles"):
                    with st.spinner("Checking the claim…"):
                        run_judge(current, mode)
                    st.rerun()
            elif mode in current:
                evidence_view(current[mode])
                if plan.all_passages:
                    with st.container(key="evidence_selection"):
                        selection_view(plan)
        with right:
            st.subheader("Sources")
            groups = current["groups"]
            readable = sum(len(group.articles) for group in groups)
            if groups:
                group_label = "source group" if len(groups) == 1 else "source groups"
                st.caption(f"{readable} of {len(current['articles'])} articles read · {len(groups)} {group_label}")
            else:
                st.caption("No article text available.")
            for index, group in enumerate(groups, 1):
                title = (
                    f"Group {index} · {len(group.articles)} related articles"
                    if len(group.articles) > 1
                    else f"{publication(group.articles[0])} · Group {index}"
                )
                with st.expander(title, expanded=index == 1):
                    st.caption(group.reason)
                    for source in group.articles:
                        source_view(source)
            unavailable = [item for item in current["articles"] if not item.text]
            if unavailable:
                with st.expander(f"Could not read {len(unavailable)} of the articles"):
                    for item in unavailable:
                        source_view(item)
                        st.caption(item.status)
        comparison_view(current)
