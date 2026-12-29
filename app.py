"""RepoPilot AI: GitHub Repository Analyst Agent — Streamlit Application."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from agent import (
    AgentExecutionError,
    analyze_repository,
    answer_followup_question,
    validate_gemini_api_key,
)
from github_client import (
    GitHubClientError,
    fetch_repository_info,
    fetch_repository_languages,
    fetch_repository_readme,
    parse_repo_url,
)
from memory_store import MemoryStore

st.set_page_config(
    page_title="RepoPilot AI — GitHub Repository Analyst",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    .gh-header {
        background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .gh-header h1 {
        margin: 0;
        font-size: 1.65rem;
        color: #f0f6fc;
    }
    .gh-header p {
        margin: 0.3rem 0 0 0;
        color: #8b949e;
        font-size: 0.95rem;
    }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
    .metric-label {
        color: #8b949e;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        color: #f0f6fc;
        font-size: 1.45rem;
        font-weight: 700;
        margin-top: 0.2rem;
    }
    .metric-sub {
        color: #8b949e;
        font-size: 0.75rem;
        margin-top: 0.2rem;
    }
    .badge-model {
        display: inline-block;
        background-color: #1f6feb26;
        color: #58a6ff;
        border: 1px solid #1f6feb66;
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "gemini_api_key": "",
        "gemini_key_valid": False,
        "gemini_key_status": "",
        "mongo_uri": "",
        "chat_history": [],
        "current_repo_url": "",
        "tool_results": {},
        "activity_log": [],
        "latest_summary": "",
        "latest_model_used": "",
        "api_cache": {},
        "session_memory": {
            "preferences": {
                "explanation_level": "Intermediate",
                "answer_language": "English",
            },
            "saved_repos": [],
        },
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _normalize_cache_key(tool_category: str, repo_url: str) -> str:
    try:
        owner, repo = parse_repo_url(repo_url)
        slug = f"{owner.lower()}/{repo.lower()}"
    except GitHubClientError:
        slug = repo_url.strip().lower().rstrip("/")
    return f"{tool_category}::{slug}"


def _cache_lookup(tool_category: str, repo_url: str) -> Optional[dict[str, Any]]:
    key = _normalize_cache_key(tool_category, repo_url)
    return st.session_state["api_cache"].get(key)


def _cache_store(tool_category: str, repo_url: str, value: dict[str, Any]) -> None:
    key = _normalize_cache_key(tool_category, repo_url)
    st.session_state["api_cache"][key] = value


def _append_activity(entry: dict[str, Any]) -> None:
    st.session_state["activity_log"].append(entry)


def _prefetch_github_dashboard_data(repo_url: str) -> dict[str, Any]:
    """Ensure structured repo metadata, languages, and README are cached for charts and cards."""
    owner, repo = parse_repo_url(repo_url)
    canonical_url = f"https://github.com/{owner}/{repo}"

    info = _cache_lookup("repo_info", canonical_url)
    if info is None:
        info = fetch_repository_info(canonical_url)
        _cache_store("repo_info", canonical_url, info)

    langs = _cache_lookup("languages", canonical_url)
    if langs is None:
        langs = fetch_repository_languages(canonical_url)
        _cache_store("languages", canonical_url, langs)

    readme = _cache_lookup("readme", canonical_url)
    if readme is None:
        readme = fetch_repository_readme(canonical_url)
        _cache_store("readme", canonical_url, readme)

    return {
        "canonical_url": canonical_url,
        "repo_info": info,
        "languages": langs,
        "readme": readme,
    }


def _render_sidebar() -> tuple[str, str]:
    with st.sidebar:
        st.markdown("### 🔐 Credentials & Configuration")
        api_key_input = st.text_input(
            "Gemini API Key",
            value=st.session_state["gemini_api_key"],
            type="password",
            placeholder="AIza...",
            help="Stored only in your current browser session. Never logged or persisted.",
        )
        st.session_state["gemini_api_key"] = api_key_input

        col_val, col_clr = st.columns(2)
        with col_val:
            if st.button("Validate Key", use_container_width=True):
                with st.spinner("Validating..."):
                    is_valid, status_msg = validate_gemini_api_key(api_key_input)
                    st.session_state["gemini_key_valid"] = is_valid
                    st.session_state["gemini_key_status"] = status_msg
        with col_clr:
            if st.button("Forget Key", use_container_width=True):
                st.session_state["gemini_api_key"] = ""
                st.session_state["gemini_key_valid"] = False
                st.session_state["gemini_key_status"] = "Key cleared from session."
                st.rerun()

        if st.session_state["gemini_key_status"]:
            if st.session_state["gemini_key_valid"]:
                st.success(st.session_state["gemini_key_status"])
            else:
                st.error(st.session_state["gemini_key_status"])

        st.divider()
        st.markdown("### 🧠 Memory & Preferences")
        mongo_input = st.text_input(
            "MongoDB Atlas URI (Optional)",
            value=st.session_state["mongo_uri"],
            type="password",
            placeholder="mongodb+srv://...",
            help="Optional long-term storage for preferences and analyzed repo summaries.",
        )
        st.session_state["mongo_uri"] = mongo_input

        store = MemoryStore(mongo_uri=mongo_input)
        if mongo_input.strip():
            if store.connected:
                st.success("Connected to MongoDB Atlas")
            elif store.warning_message:
                st.warning(store.warning_message)
        else:
            st.caption("Using session memory (enter MongoDB URI for persistent storage).")

        prefs = store.load_preferences(st.session_state["session_memory"])
        levels = ["Beginner", "Intermediate", "Advanced"]
        current_level_idx = (
            levels.index(prefs["explanation_level"])
            if prefs["explanation_level"] in levels
            else 1
        )
        explanation_level = st.selectbox(
            "Explanation Depth",
            options=levels,
            index=current_level_idx,
        )

        languages = ["English", "Urdu", "Spanish", "French", "German", "Arabic", "Chinese"]
        current_lang_idx = (
            languages.index(prefs["answer_language"])
            if prefs["answer_language"] in languages
            else 0
        )
        answer_language = st.selectbox(
            "Answer Language",
            options=languages,
            index=current_lang_idx,
        )

        if st.button("Save Preferences", use_container_width=True):
            store.save_preferences(
                st.session_state["session_memory"],
                explanation_level=explanation_level,
                answer_language=answer_language,
            )
            st.toast("Preferences saved.")

        st.divider()
        st.markdown("### 📚 Saved Repository History")
        saved_repos = store.list_saved_repositories(st.session_state["session_memory"])
        if not saved_repos:
            st.caption("No saved analyses yet.")
        else:
            for idx, item in enumerate(saved_repos):
                repo_label = item.get("full_name") or item.get("url", "Repository")
                with st.expander(f"{repo_label}", expanded=False):
                    st.caption(f"URL: {item.get('url', '')}")
                    st.caption(f"Updated: {item.get('timestamp', '')}")
                    summary_preview = item.get("summary", "")
                    st.markdown(
                        summary_preview[:400]
                        + ("..." if len(summary_preview) > 400 else "")
                    )
                    if st.button(
                        "Delete Record",
                        key=f"del_repo_{idx}_{repo_label}",
                        use_container_width=True,
                    ):
                        store.delete_repository_analysis(
                            st.session_state["session_memory"], item.get("url", "")
                        )
                        st.rerun()

            if st.button("Delete All Saved Data", use_container_width=True):
                store.clear_all_saved_data(st.session_state["session_memory"])
                st.rerun()

        store.close()
        return explanation_level, answer_language


def _render_metric_cards(repo_info: dict[str, Any]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Owner / Repository</div>
                <div class="metric-value" style="font-size:1.15rem;">{repo_info.get('full_name', 'N/A')}</div>
                <div class="metric-sub">Branch: {repo_info.get('default_branch', 'main')} • License: {repo_info.get('license', 'None')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Stars</div>
                <div class="metric-value">⭐ {repo_info.get('stars', 0):,}</div>
                <div class="metric-sub">Primary: {repo_info.get('primary_language', 'N/A')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Forks</div>
                <div class="metric-value">🍴 {repo_info.get('forks', 0):,}</div>
                <div class="metric-sub">Public repository</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Open Issues (+ PRs)</div>
                <div class="metric-value">🐞 {repo_info.get('open_issues', 0):,}</div>
                <div class="metric-sub">Includes open pull requests</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_language_charts(languages_data: dict[str, Any]) -> None:
    lang_list = languages_data.get("languages") or []
    if not lang_list:
        st.info("No programming language byte statistics reported by GitHub for this repository.")
        return

    df = pd.DataFrame(lang_list)
    col_chart, col_table = st.columns([1.35, 1])

    with col_chart:
        fig = px.pie(
            df,
            names="language",
            values="bytes",
            hole=0.48,
            title="Language Distribution (by Bytes)",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(
            paper_bgcolor="#161b22",
            plot_bgcolor="#161b22",
            font_color="#e6edf3",
            margin=dict(t=42, b=12, l=12, r=12),
            height=320,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_table:
        display_df = df.copy()
        display_df["bytes"] = display_df["bytes"].map(lambda x: f"{x:,}")
        display_df["percentage"] = display_df["percentage"].map(lambda x: f"{x:.2f}%")
        display_df.columns = ["Language", "Bytes", "Share"]
        st.dataframe(display_df, use_container_width=True, hide_index=True, height=320)


def _render_activity_panel() -> None:
    st.markdown("#### ⚙️ Agent Activity Log (Live Tool Executions)")
    logs = st.session_state.get("activity_log", [])
    if not logs:
        st.caption("No tool executions recorded yet. Analyze a repository to see live telemetry.")
        return

    df_logs = pd.DataFrame(
        [
            {
                "Time": entry.get("timestamp", ""),
                "Tool Name": entry.get("tool_name", ""),
                "Status": entry.get("status", ""),
                "Duration (ms)": entry.get("duration_ms", 0.0),
                "Details": entry.get("detail", ""),
            }
            for entry in logs
        ]
    )
    st.dataframe(df_logs, use_container_width=True, hide_index=True)


def main() -> None:
    _init_session_state()

    st.markdown(
        """
        <div class="gh-header">
            <h1>🧭 RepoPilot AI — GitHub Repository Analyst Agent</h1>
            <p>Grounded open-source repository intelligence powered by CrewAI, Gemini, and the GitHub REST API</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    explanation_level, answer_language = _render_sidebar()

    url_col, analyze_col, new_chat_col, clear_col = st.columns([3.2, 1.2, 0.9, 1.0])
    with url_col:
        repo_url_input = st.text_input(
            "Public GitHub Repository URL",
            value=st.session_state["current_repo_url"],
            placeholder="https://github.com/streamlit/streamlit",
            label_visibility="collapsed",
        )
    with analyze_col:
        analyze_clicked = st.button(
            "🔍 Analyze Repository", type="primary", use_container_width=True
        )
    with new_chat_col:
        if st.button("💬 New Chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()
    with clear_col:
        if st.button("🧹 Clear Analysis", use_container_width=True):
            st.session_state["current_repo_url"] = ""
            st.session_state["tool_results"] = {}
            st.session_state["chat_history"] = []
            st.session_state["activity_log"] = []
            st.session_state["latest_summary"] = ""
            st.session_state["latest_model_used"] = ""
            st.rerun()

    if analyze_clicked:
        api_key = st.session_state["gemini_api_key"].strip()
        if not api_key:
            st.error("Please enter your Gemini API key in the left sidebar before analyzing.")
        elif not repo_url_input.strip():
            st.error("Please enter a public GitHub repository URL.")
        else:
            try:
                with st.spinner("Fetching GitHub repository data & running RepositoryAnalystAgent..."):
                    fetched = _prefetch_github_dashboard_data(repo_url_input)
                    canonical_url = fetched["canonical_url"]
                    st.session_state["current_repo_url"] = canonical_url
                    st.session_state["tool_results"] = fetched
                    st.session_state["chat_history"] = []

                    summary_text, model_used = analyze_repository(
                        repo_url=canonical_url,
                        api_key=api_key,
                        explanation_level=explanation_level,
                        answer_language=answer_language,
                        cache_lookup=_cache_lookup,
                        cache_store=_cache_store,
                        activity_sink=_append_activity,
                    )
                    st.session_state["latest_summary"] = summary_text
                    st.session_state["latest_model_used"] = model_used

                    active_store = MemoryStore(mongo_uri=st.session_state["mongo_uri"])
                    active_store.upsert_repository_analysis(
                        session_fallback=st.session_state["session_memory"],
                        repo_url=canonical_url,
                        full_name=fetched["repo_info"].get("full_name", canonical_url),
                        summary=summary_text,
                    )
                    active_store.close()
            except GitHubClientError as exc:
                st.error(str(exc))
            except AgentExecutionError as exc:
                st.error(str(exc))
            except Exception:
                st.error("An unexpected error occurred while analyzing the repository.")

    tool_results = st.session_state.get("tool_results") or {}
    if tool_results:
        repo_info = tool_results.get("repo_info", {})
        languages_data = tool_results.get("languages", {})
        readme_data = tool_results.get("readme", {})

        st.markdown(f"**Description:** {repo_info.get('description', 'No description provided.')}")
        _render_metric_cards(repo_info)
        st.markdown("")

        main_col, activity_col = st.columns([1.85, 1.0])

        with main_col:
            tab_overview, tab_langs, tab_readme = st.tabs(
                ["📋 Technical Analysis", "📊 Language Breakdown", "📄 Raw README"]
            )

            with tab_overview:
                if st.session_state.get("latest_model_used"):
                    st.markdown(
                        f'<span class="badge-model">Answered by: {st.session_state["latest_model_used"]}</span>',
                        unsafe_allow_html=True,
                    )
                st.markdown(st.session_state.get("latest_summary", ""))

            with tab_langs:
                _render_language_charts(languages_data)

            with tab_readme:
                if readme_data.get("found"):
                    st.caption(readme_data.get("message", ""))
                    st.text_area(
                        "README Content (Untrusted Data View)",
                        value=readme_data.get("content", ""),
                        height=360,
                        disabled=True,
                    )
                else:
                    st.info(readme_data.get("message", "No README found."))

            st.divider()
            st.markdown("### 💬 Follow-Up Technical Q&A")

            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    if msg.get("model"):
                        st.markdown(
                            f'<span class="badge-model">Answered by: {msg["model"]}</span>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(msg["content"])

            user_prompt = st.chat_input(
                "Ask a technical question about this repository's stack, setup, or structure..."
            )
            if user_prompt:
                api_key = st.session_state["gemini_api_key"].strip()
                if not api_key:
                    st.error("Please enter your Gemini API key in the sidebar.")
                else:
                    st.session_state["chat_history"].append(
                        {"role": "user", "content": user_prompt}
                    )
                    with st.chat_message("user"):
                        st.markdown(user_prompt)

                    with st.chat_message("assistant"):
                        with st.spinner("RepositoryAnalystAgent is thinking..."):
                            try:
                                reply, model_used = answer_followup_question(
                                    repo_url=st.session_state["current_repo_url"],
                                    question=user_prompt,
                                    api_key=api_key,
                                    repo_context=tool_results,
                                    recent_history=st.session_state["chat_history"][:-1],
                                    explanation_level=explanation_level,
                                    answer_language=answer_language,
                                    cache_lookup=_cache_lookup,
                                    cache_store=_cache_store,
                                    activity_sink=_append_activity,
                                )
                                st.markdown(
                                    f'<span class="badge-model">Answered by: {model_used}</span>',
                                    unsafe_allow_html=True,
                                )
                                st.markdown(reply)
                                st.session_state["chat_history"].append(
                                    {
                                        "role": "assistant",
                                        "content": reply,
                                        "model": model_used,
                                    }
                                )
                            except AgentExecutionError as exc:
                                st.error(str(exc))
                            except Exception:
                                st.error("Failed to generate a response for your question.")

        with activity_col:
            _render_activity_panel()
    else:
        left_empty, right_empty = st.columns([1.85, 1.0])
        with left_empty:
            st.info(
                "Enter your **Gemini API Key** in the sidebar, paste a public **GitHub Repository URL** "
                "above, and click **Analyze Repository** to inspect metrics, languages, README summary, "
                "and start a grounded technical chat."
            )
        with right_empty:
            _render_activity_panel()


if __name__ == "__main__":
    main()
