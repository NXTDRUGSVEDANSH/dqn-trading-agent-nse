"""Visual system for the dashboard.

One rule governs colour here: green and red are DATA, never decoration. They
mean direction and nothing else -- gain or loss, buy or sell, ahead of or
behind buy-and-hold. Every piece of chrome stays achromatic, so when something
on screen is green the eye can trust it is telling you a sign, not a mood.

The palette is black/green/red because that is the vernacular of a trading
tape. The greens and reds are the muted, high-legibility pair used on exchange
boards rather than saturated signal colours, so a long column of them stays
readable.
"""

BLACK   = "#06080A"   # board
PANEL   = "#0E1216"   # raised surface
RULE    = "#1E252B"   # hairlines
INK     = "#E8ECEF"   # primary text
DIM     = "#79858F"   # secondary text
UP      = "#12B76A"   # gain, buy, ahead
DOWN    = "#E5484D"   # loss, sell, behind
NEUTRAL = "#5B6B7A"   # price line, position fill

FONT = "Archivo, system-ui, sans-serif"


def sign_colour(x):
    return UP if x >= 0 else DOWN


CSS = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, [class*="st-"], .stApp {{ font-family: {FONT}; }}
.stApp {{ background: {BLACK}; color: {INK}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1240px; }}

/* numbers must align in columns */
.stApp [data-testid="stDataFrame"], .verdict, .rail, .stApp table {{
  font-variant-numeric: tabular-nums;
}}

/* --- masthead ------------------------------------------------------- */
.mast {{
  display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap;
  border-bottom: 1px solid {RULE}; padding-bottom: 12px; margin-bottom: 26px;
}}
.mast h1 {{ font-size: 21px; font-weight: 600; margin: 0; letter-spacing: .01em; color: {INK}; }}
.mast .sym {{ font-size: 15px; font-weight: 600; color: {INK}; }}
.mast .meta {{ margin-left: auto; font-size: 13.5px; color: {DIM}; }}

/* --- the verdict: one number, the spread ---------------------------- */
.verdict {{ margin: 0 0 30px; }}
.verdict .q {{ font-size: 15px; color: {DIM}; margin-bottom: 6px; }}
.verdict .n {{
  font-size: clamp(48px, 8.5vw, 86px); font-weight: 700; line-height: .96;
  letter-spacing: -.025em; margin: 0;
}}
.verdict .against {{ display: flex; gap: 30px; flex-wrap: wrap; margin-top: 16px; }}
.verdict .against div {{ font-size: 14px; color: {DIM}; }}
.verdict .against b {{ display: block; font-size: 23px; font-weight: 600; color: {INK}; margin-top: 2px; }}
.verdict .terms {{ font-size: 13.5px; color: {DIM}; margin-top: 16px; max-width: 72ch; line-height: 1.6; }}
.verdict .seen {{ color: {DOWN}; }}

/* --- metric rail, flush left, no cards ------------------------------ */
.rail {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(132px, 1fr));
  border-top: 1px solid {RULE}; border-bottom: 1px solid {RULE};
  margin-bottom: 30px;
}}
.rail .cell {{ padding: 14px 18px 15px; border-left: 1px solid {RULE}; }}
.rail .cell:first-child {{ border-left: 0; padding-left: 0; }}
.rail .k {{ font-size: 13px; color: {DIM}; margin-bottom: 5px; }}
.rail .v {{ font-size: 24px; font-weight: 600; line-height: 1.1; }}
.rail .d {{ font-size: 13px; margin-top: 3px; }}
.rail .d.flat {{ color: {DIM}; }}

/* --- sidebar -------------------------------------------------------- */
section[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {RULE}; }}
section[data-testid="stSidebar"] h2 {{
  font-size: 13.5px; font-weight: 600; color: {DIM};
  border-bottom: 1px solid {RULE}; padding-bottom: 7px; margin: 22px 0 12px;
}}
.stApp .stButton > button {{
  background: {UP}; color: {BLACK}; border: 0; border-radius: 2px;
  font-weight: 600; padding: .55rem 1rem;
}}
.stApp .stButton > button:hover {{ background: #0FA35E; color: {BLACK}; }}
.stApp .stButton > button:disabled {{ background: {RULE}; color: {DIM}; }}
.stApp .stButton > button:focus-visible {{ outline: 2px solid {INK}; outline-offset: 2px; }}

/* --- period selector reads as a tab strip --------------------------- */
div[role="radiogroup"] {{ gap: 22px; border-bottom: 1px solid {RULE}; padding-bottom: 9px; margin-bottom: 22px; }}
div[role="radiogroup"] label {{ color: {DIM}; }}

.stApp [data-testid="stExpander"] details {{
  border: 1px solid {RULE}; border-radius: 2px; background: {PANEL};
}}
.stApp hr {{ border-color: {RULE}; }}
.stApp a {{ color: {UP}; }}
#MainMenu, footer {{ visibility: hidden; }}

@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; transition: none !important; }} }}
</style>
"""


# Markdown ends an HTML block at the first blank line, and treats a line
# indented four spaces or more as a code block. Either one cuts a <style> tag
# in half and prints the remainder on the page as text. Strip indentation and
# blank lines so the CSS always arrives as one contiguous HTML block.
CSS = "\n".join(l.strip() for l in CSS.splitlines() if l.strip())


def plotly_layout(height, title=None):
    """Chart chrome that matches the board: dark, hairline grid, no box."""
    return dict(
        height=height,
        title=dict(text=title, font=dict(size=14, color=DIM), x=0, xanchor="left") if title else None,
        paper_bgcolor=BLACK,
        plot_bgcolor=BLACK,
        font=dict(family=FONT, color=DIM, size=12.5),
        margin=dict(l=8, r=8, t=38 if title else 12, b=8),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=PANEL, bordercolor=RULE, font=dict(color=INK)),
        xaxis=dict(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE),
        yaxis=dict(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=DIM), orientation="h",
                    yanchor="bottom", y=1.0, xanchor="right", x=1),
    )
