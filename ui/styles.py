"""Styling and HTML rendering helpers for the Voyage AI Streamlit interface."""
from __future__ import annotations

import textwrap

import streamlit as st


def render_html(content: str) -> None:
    """Render HTML markup cleanly inside Streamlit without accidental code blocks."""
    cleaned = "\n".join(line.strip() for line in textwrap.dedent(content).splitlines())
    st.markdown(cleaned.strip(), unsafe_allow_html=True)


CUSTOM_CSS = """
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #0b1120;
    --surface: #121b2f;
    --surface-2: #18243d;
    --surface-input: #0e1627;
    --border: #263550;
    --border-strong: #374a6d;
    --text: #f8fafc;
    --text-body: #e2e8f0;
    --muted: #9fb0c7;
    --subtle: #7f91aa;
    --accent: #8b5cf6;
    --accent-hover: #7c3aed;
    --accent-soft: rgba(139, 92, 246, 0.14);
    --cyan: #38bdf8;
    --success: #34d399;
    --warning: #fbbf24;
}

.stApp {
    background-color: var(--bg);
    background-image: radial-gradient(ellipse 80% 40% at 50% -10%, rgba(139, 92, 246, 0.14), transparent 70%);
    color: var(--text);
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    max-width: 1160px;
    padding-top: 1.75rem;
    padding-bottom: 3.5rem;
}

#MainMenu,
footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

p, .stMarkdown p {
    color: var(--text-body);
    line-height: 1.65;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.4px;
}

.brand-logo {
    width: 42px;
    height: 42px;
    display: flex;
    justify-content: center;
    align-items: center;
    border-radius: 12px;
    font-size: 20px;
    background: var(--accent);
    color: #ffffff;
}

.brand-accent {
    color: #a78bfa;
}

.status-wrap {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 8px;
    padding-top: 4px;
    flex-wrap: wrap;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

.status-online {
    border: 1px solid rgba(52, 211, 153, 0.35);
    background: rgba(52, 211, 153, 0.12);
    color: #6ee7b7;
}

.status-warn {
    border: 1px solid rgba(251, 191, 36, 0.35);
    background: rgba(251, 191, 36, 0.12);
    color: #fde68a;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--success);
}

.status-dot-warn {
    background: var(--warning);
}

.hero {
    padding: 28px 0 18px;
}

.eyebrow {
    color: #a78bfa;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    margin-top: 10px;
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(30px, 4.2vw, 46px);
    font-weight: 700;
    line-height: 1.14;
    letter-spacing: -1.3px;
}

.hero-accent {
    color: #a78bfa;
}

.hero-subtitle {
    max-width: 680px;
    margin-top: 10px;
    color: var(--muted);
    font-size: 15px;
    line-height: 1.7;
}

.section-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 20px;
    font-weight: 700;
}

.section-subtitle {
    margin-top: 4px;
    margin-bottom: 14px;
    color: var(--muted);
    font-size: 13.5px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
}

.card-heading {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 4px;
}

.card-icon {
    width: 34px;
    height: 34px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    background: var(--accent-soft);
    font-size: 16px;
    flex-shrink: 0;
}

.card-heading-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 700;
}

.card-description {
    margin-left: 46px;
    margin-bottom: 12px;
    color: var(--muted);
    font-size: 12.5px;
}

.agent-card {
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 10px;
    transition: border-color 0.18s ease, background-color 0.18s ease;
}

.agent-card-active {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.16), rgba(18, 27, 47, 0.96));
    border: 1px solid rgba(139, 92, 246, 0.72);
    box-shadow: 0 0 0 1px rgba(139, 92, 246, 0.22);
}

.agent-card-inactive {
    background: var(--surface-input);
    border: 1px solid var(--border);
}

.agent-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
}

.agent-card-title-row {
    display: flex;
    align-items: center;
    gap: 10px;
}

.agent-card-icon {
    width: 34px;
    height: 34px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    font-size: 16px;
    background: var(--surface-2);
    border: 1px solid var(--border);
}

.agent-card-active .agent-card-icon {
    background: var(--accent-soft);
    border-color: rgba(139, 92, 246, 0.45);
}

.agent-card-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 15.5px;
    font-weight: 700;
}

.agent-card-desc {
    color: var(--muted);
    font-size: 12.5px;
    margin-top: 8px;
    line-height: 1.45;
}

.agent-status-pill {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
}

.agent-status-on {
    background: rgba(139, 92, 246, 0.22);
    border: 1px solid rgba(167, 139, 250, 0.55);
    color: #ddd6fe;
}

.agent-status-off {
    background: rgba(148, 163, 184, 0.1);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: var(--subtle);
}

.search-route-hint {
    color: var(--muted);
    font-size: 12.5px;
    padding: 10px 14px;
    border-radius: 10px;
    background: var(--surface-input);
    border: 1px solid var(--border);
}

.stApp label {
    color: #dbe5f3 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.4px;
}

.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTextArea textarea {
    background: var(--surface-input) !important;
    color: var(--text) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

.stTextInput input:focus,
.stNumberInput input:focus,
.stDateInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.22) !important;
    outline: none !important;
}

.stTextArea textarea {
    font-size: 14px !important;
    line-height: 1.6 !important;
    padding: 12px 14px !important;
}

div[data-baseweb="select"] > div {
    background: var(--surface-input) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    min-height: 44px;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

div[data-baseweb="select"]:focus-within > div {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.22) !important;
}

div[data-baseweb="select"] * {
    color: var(--text) !important;
}

div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border-strong) !important;
}

div[role="option"] {
    background: var(--surface-2) !important;
    color: var(--text) !important;
}

div[role="option"]:hover,
div[role="option"][aria-selected="true"] {
    background: #273756 !important;
}

.stButton button,
.stFormSubmitButton button {
    min-height: 44px;
    border-radius: 10px;
    font-weight: 600;
    transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}

.stButton button[kind="primary"],
.stButton button[data-testid="stBaseButton-primary"],
.stFormSubmitButton button {
    border: 1px solid rgba(139, 92, 246, 0.65) !important;
    background: var(--accent) !important;
    color: #ffffff !important;
}

.stButton button[kind="primary"]:hover:not(:disabled),
.stButton button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
.stFormSubmitButton button:hover:not(:disabled) {
    background: var(--accent-hover) !important;
    border-color: #a78bfa !important;
    box-shadow: 0 4px 14px rgba(124, 58, 237, 0.35);
}

.stButton button[kind="secondary"],
.stButton button[data-testid="stBaseButton-secondary"] {
    border: 1px solid var(--border-strong) !important;
    background: var(--surface-2) !important;
    color: var(--text-body) !important;
}

.stButton button[kind="secondary"]:hover:not(:disabled),
.stButton button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
    border-color: rgba(139, 92, 246, 0.7) !important;
    background: #1f2e4d !important;
    color: #ffffff !important;
}

.stButton button:focus-visible,
.stFormSubmitButton button:focus-visible {
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.35) !important;
}

.stButton button:disabled {
    opacity: 0.45 !important;
    cursor: not-allowed !important;
    box-shadow: none !important;
}

.summary-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
    padding: 16px 20px;
    border-radius: 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    margin-bottom: 16px;
}

.summary-route {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: var(--text);
}

.summary-sub {
    color: var(--muted);
    font-size: 13px;
    margin-top: 2px;
}

.summary-stats {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.stat-chip {
    padding: 6px 12px;
    border-radius: 999px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text-body);
    font-size: 12px;
    font-weight: 600;
}

.highlight-card,
.flight-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
}

.highlight-top,
.flight-card-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 14px;
    flex-wrap: wrap;
}

.hotel-card-header {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 230px;
    align-items: start;
    gap: 20px;
}

.hotel-head-left {
    display: flex;
    gap: 14px;
    align-items: flex-start;
    min-width: 0;
}

.hotel-head-info {
    min-width: 0;
    flex: 1;
}

.hotel-price-col {
    text-align: right;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 6px;
    min-width: 0;
}

.hotel-price-col .muted-note {
    max-width: 230px;
    text-align: right;
    line-height: 1.35;
}

.hotel-thumb {
    width: 84px;
    height: 68px;
    object-fit: cover;
    border-radius: 10px;
    border: 1px solid var(--border);
    flex-shrink: 0;
}

.highlight-badge,
.flight-tag {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
}

.badge-cheapest,
.tag-cheapest {
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #6ee7b7;
}

.badge-shortest,
.tag-shortest {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #7dd3fc;
}

.tag-direct {
    background: rgba(139, 92, 246, 0.16);
    border: 1px solid rgba(139, 92, 246, 0.38);
    color: #c4b5fd;
}

.tag-stops {
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #cbd5e1;
}

.highlight-price,
.flight-price {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 22px;
    font-weight: 700;
    color: var(--text);
}

.highlight-airline,
.flight-airline {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 700;
    color: var(--text);
}

.highlight-meta,
.flight-route {
    margin-top: 4px;
    color: var(--muted);
    font-size: 13px;
}

.flight-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 8px;
}

.flight-price-col {
    text-align: right;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 8px;
}

.book-btn {
    display: inline-block;
    padding: 8px 14px;
    border-radius: 9px;
    background: var(--accent);
    color: #ffffff !important;
    font-size: 12.5px;
    font-weight: 600;
    text-decoration: none !important;
}

.book-link-inline {
    color: var(--cyan) !important;
    font-size: 13px;
    font-weight: 600;
    text-decoration: none;
}

.legs-container {
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.leg-row {
    background: var(--surface-input);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
}

.leg-label {
    color: #a78bfa;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.7px;
    text-transform: uppercase;
    margin-bottom: 4px;
}

.leg-details {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    color: var(--text-body);
    font-size: 13px;
}

.muted-note {
    color: var(--muted);
    font-size: 12px;
}

.disclaimer-box {
    margin-top: 12px;
    padding: 12px 16px;
    border-radius: 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--muted);
    font-size: 12.5px;
}

.dates-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 14px;
    background: var(--surface);
}

.dates-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
}

.dates-table th {
    text-align: left;
    padding: 12px 16px;
    background: var(--surface-2);
    color: var(--text);
    border-bottom: 1px solid var(--border);
}

.dates-table td {
    padding: 11px 16px;
    color: var(--text-body);
    border-bottom: 1px solid var(--border);
}

.activity-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    margin-bottom: 8px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface-input);
    flex-wrap: wrap;
}

.activity-name { color: var(--text); font-weight: 600; font-size: 13px; }
.activity-args { color: var(--muted); font-size: 12px; font-family: monospace; }
.activity-meta { color: #6ee7b7; font-size: 11.5px; font-weight: 600; }
.activity-meta-err { color: #fca5a5; font-size: 11.5px; font-weight: 600; }

.ecosystem-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-top: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
}

.ecosystem-active {
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #6ee7b7;
}

.ecosystem-soon {
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #cbd5e1;
}

hr { border-color: var(--border) !important; margin: 22px 0 !important; }

@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
        padding-bottom: 2.5rem;
    }

    .status-wrap {
        justify-content: flex-start;
        padding-top: 8px;
    }

    .hero {
        padding: 18px 0 12px;
    }

    .card-description {
        margin-left: 0;
    }

    .flight-price-col {
        text-align: left;
        align-items: flex-start;
        width: 100%;
    }

    .hotel-card-header {
        grid-template-columns: 1fr;
    }

    .hotel-price-col {
        text-align: left;
        align-items: flex-start;
        width: 100%;
    }

    .hotel-price-col .muted-note {
        max-width: none;
        text-align: left;
    }

    .book-btn {
        width: 100%;
        text-align: center;
    }

    .summary-bar {
        padding: 14px;
    }
}

</style>
"""
