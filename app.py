import os
import re
import secrets
import urllib.parse
from typing import Dict, List, Optional, Tuple

import requests
import streamlit as st
from groq import Groq

# ==============================================================================
# 1. PAGE CONFIG & MINIMALIST UI STYLING
# ==============================================================================
st.set_page_config(
    page_title="LinkedIn Post Agent",
    page_icon="💼",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        #MainMenu, footer, header {visibility: hidden;}
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 720px;
        }
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
            height: 2.85rem;
        }
        div[data-testid="stLinkButton"] > a {
            border-radius: 8px;
            font-weight: 600;
            height: 2.85rem;
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            background-color: #0A66C2;
            color: #FFFFFF !important;
            border: none;
            text-decoration: none;
        }
        div[data-testid="stLinkButton"] > a:hover {
            background-color: #004182;
            color: #FFFFFF !important;
        }
        .char-counter {
            font-size: 0.85rem;
            color: #666666;
            text-align: right;
            margin-top: -0.5rem;
            margin-bottom: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 2. SECRET LOADING & ASCII SANITIZATION
# ==============================================================================
def _sanitize_ascii(value: Optional[str]) -> str:
    """Strip accidental non-ASCII characters and whitespace to prevent httpx header errors."""
    if not value:
        return ""
    return "".join(ch for ch in str(value).strip() if ord(ch) < 128)


def get_config(key: str) -> str:
    """Retrieve configuration strictly from st.secrets with os.environ fallback."""
    val = None
    try:
        if key in st.secrets:
            val = st.secrets[key]
    except Exception:
        pass
    if not val:
        val = os.environ.get(key, "")
    return _sanitize_ascii(val)


GROQ_API_KEY = get_config("GROQ_API_KEY")
LINKEDIN_CLIENT_ID = get_config("LINKEDIN_CLIENT_ID")
LINKEDIN_CLIENT_SECRET = get_config("LINKEDIN_CLIENT_SECRET")
LINKEDIN_REDIRECT_URI = get_config("LINKEDIN_REDIRECT_URI")

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = "202606"


# ==============================================================================
# 3. LINKEDIN NATIVE UNICODE FORMATTER
# ==============================================================================
def _to_unicode_style(text: str, style: str) -> str:
    """
    Convert ASCII alphanumeric characters into Mathematical Sans-Serif Unicode blocks:
    - bold:        U+1D5D4 (A-Z), U+1D5EE (a-z), U+1D7EC (0-9)
    - italic:      U+1D608 (A-Z), U+1D622 (a-z)
    - bold_italic: U+1D63C (A-Z), U+1D656 (a-z), U+1D7EC (0-9)
    """
    result = []
    for ch in text:
        code = ord(ch)
        if "A" <= ch <= "Z":
            offset = code - ord("A")
            if style == "bold":
                result.append(chr(0x1D5D4 + offset))
            elif style == "italic":
                result.append(chr(0x1D608 + offset))
            elif style == "bold_italic":
                result.append(chr(0x1D63C + offset))
            else:
                result.append(ch)
        elif "a" <= ch <= "z":
            offset = code - ord("a")
            if style == "bold":
                result.append(chr(0x1D5EE + offset))
            elif style == "italic":
                result.append(chr(0x1D622 + offset))
            elif style == "bold_italic":
                result.append(chr(0x1D656 + offset))
            else:
                result.append(ch)
        elif "0" <= ch <= "9" and style in ("bold", "bold_italic"):
            offset = code - ord("0")
            result.append(chr(0x1D7EC + offset))
        else:
            result.append(ch)
    return "".join(result)


def format_for_linkedin(raw_text: str) -> str:
    """
    Transform Markdown syntax into clean LinkedIn-native Unicode styling and plain bullets
    while preserving URLs intact.
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n")

    # 1. Protect URLs from slash/underscore formatting
    url_placeholders: List[str] = []

    def _mask_url(match: re.Match) -> str:
        url_placeholders.append(match.group(0))
        return f"__URLTOKEN{len(url_placeholders) - 1}__"

    text = re.sub(r"https?://[^\s\)\]]+", _mask_url, text)

    # 2. Strip fenced code blocks and horizontal rules
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)
    text = text.replace("```", "")
    text = re.sub(r"(?m)^\s*([-*_]){3,}\s*$", "", text)

    # 3. Convert Markdown headings (#, ##, ###) to Unicode Sans-Serif Bold
    text = re.sub(
        r"(?m)^\s*#{1,6}\s+(.+?)\s*$",
        lambda m: _to_unicode_style(m.group(1), "bold"),
        text,
    )

    # 4. Convert ***bold italic*** and ___bold italic___
    text = re.sub(
        r"\*\*\*(.+?)\*\*\*",
        lambda m: _to_unicode_style(m.group(1), "bold_italic"),
        text,
    )
    text = re.sub(
        r"___(.+?)___",
        lambda m: _to_unicode_style(m.group(1), "bold_italic"),
        text,
    )

    # 5. Convert **bold**, __bold__, and //highlighted// to Unicode Sans-Serif Bold
    text = re.sub(
        r"\*\*(.+?)\*\*",
        lambda m: _to_unicode_style(m.group(1), "bold"),
        text,
    )
    text = re.sub(
        r"__(.+?)__",
        lambda m: _to_unicode_style(m.group(1), "bold"),
        text,
    )
    text = re.sub(
        r"(?<![:/])//([^/\n]+?)//",
        lambda m: _to_unicode_style(m.group(1), "bold"),
        text,
    )

    # 6. Convert *italic* and _italic_ to Unicode Sans-Serif Italic
    text = re.sub(
        r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)",
        lambda m: _to_unicode_style(m.group(1), "italic"),
        text,
    )
    text = re.sub(
        r"(?<!_)_(?!\s)(.+?)(?<!\s)_(?!_)",
        lambda m: _to_unicode_style(m.group(1), "italic"),
        text,
    )

    # 7. Convert Markdown unordered list items (- or *) into clean • bullets
    text = re.sub(r"(?m)^(\s*)[-*]\s+", r"\1• ", text)

    # 8. Strip inline backticks
    text = re.sub(r"`([^`\n]+)`", r"\1", text)

    # 9. Restore masked URLs
    for idx, original_url in enumerate(url_placeholders):
        text = text.replace(f"__URLTOKEN{idx}__", original_url)

    # 10. Collapse excessive blank lines (max 2 consecutive newlines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


# ==============================================================================
# 4. LINKEDIN CHUNKING ENGINE (UNLIMITED LENGTH SUPPORT)
# ==============================================================================
def split_into_linkedin_chunks(text: str, max_chars: int = 2950) -> List[str]:
    """
    Split text cleanly along paragraph or sentence boundaries so every chunk
    stays safely under LinkedIn's 3,000-character hard limit.
    Adds (1/N) part indicators when split across multiple posts.
    """
    cleaned = text.strip()
    if len(cleaned) <= 3000:
        return [cleaned]

    # Reserve room for suffix like "\n\n(10/10)"
    effective_limit = max_chars - 12
    paragraphs = cleaned.split("\n\n")
    raw_chunks: List[str] = []
    current = ""

    def _flush_current() -> None:
        nonlocal current
        if current.strip():
            raw_chunks.append(current.strip())
        current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= effective_limit:
            current = candidate
            continue

        # Paragraph alone exceeds effective_limit -> split by sentences
        _flush_current()
        if len(para) <= effective_limit:
            current = para
            continue

        sentences = re.split(r"(?<=[.!?])\s+", para)
        for sentence in sentences:
            if len(sentence) <= effective_limit:
                sent_candidate = f"{current} {sentence}".strip() if current else sentence
                if len(sent_candidate) <= effective_limit:
                    current = sent_candidate
                else:
                    _flush_current()
                    current = sentence
            else:
                # Hard word-boundary split for abnormally long single sentences
                _flush_current()
                words = sentence.split(" ")
                for word in words:
                    if len(word) > effective_limit:
                        for i in range(0, len(word), effective_limit):
                            raw_chunks.append(word[i : i + effective_limit])
                    else:
                        word_candidate = f"{current} {word}".strip() if current else word
                        if len(word_candidate) <= effective_limit:
                            current = word_candidate
                        else:
                            _flush_current()
                            current = word

    _flush_current()

    total = len(raw_chunks)
    if total <= 1:
        return raw_chunks

    return [f"{chunk}\n\n({idx}/{total})" for idx, chunk in enumerate(raw_chunks, start=1)]


# ==============================================================================
# 5. LINKEDIN OAUTH 2.0 & REST API HELPERS
# ==============================================================================
def build_linkedin_auth_url() -> str:
    """Construct LinkedIn OAuth 2.0 authorization URL with OpenID & Share scopes."""
    if "oauth_state" not in st.session_state:
        st.session_state["oauth_state"] = secrets.token_urlsafe(16)

    params = {
        "response_type": "code",
        "client_id": LINKEDIN_CLIENT_ID,
        "redirect_uri": LINKEDIN_REDIRECT_URI,
        "state": st.session_state["oauth_state"],
        "scope": "openid profile w_member_social",
    }
    return f"{LINKEDIN_AUTH_URL}?{urllib.parse.urlencode(params)}"


def exchange_code_for_token(auth_code: str) -> Tuple[Optional[str], Optional[str]]:
    """Exchange authorization code for an access token."""
    payload = {
        "grant_type": "authorization_code",
        "code": _sanitize_ascii(auth_code),
        "client_id": LINKEDIN_CLIENT_ID,
        "client_secret": LINKEDIN_CLIENT_SECRET,
        "redirect_uri": LINKEDIN_REDIRECT_URI,
    }
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    resp = requests.post(LINKEDIN_TOKEN_URL, data=payload, headers=headers, timeout=20)
    if resp.status_code != 200:
        return None, f"Token Exchange Error (HTTP {resp.status_code}): {resp.text}"

    token = _sanitize_ascii(resp.json().get("access_token", ""))
    if not token:
        return None, f"Token Exchange Error: Missing access_token in response: {resp.text}"
    return token, None


def fetch_linkedin_profile(access_token: str) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Fetch user's OpenID sub ID and display name from /v2/userinfo."""
    headers = {"Authorization": f"Bearer {_sanitize_ascii(access_token)}"}
    resp = requests.get(LINKEDIN_USERINFO_URL, headers=headers, timeout=20)
    if resp.status_code != 200:
        return None, f"Profile Fetch Error (HTTP {resp.status_code}): {resp.text}"

    data = resp.json()
    sub = _sanitize_ascii(data.get("sub", ""))
    if not sub:
        return None, f"Profile Fetch Error: Missing 'sub' field in userinfo: {resp.text}"

    name = (
        data.get("name")
        or f"{data.get('given_name', '')} {data.get('family_name', '')}".strip()
        or "LinkedIn Member"
    )
    return {"sub": sub, "urn": f"urn:li:person:{sub}", "name": name}, None


def publish_to_linkedin(
    access_token: str, author_urn: str, post_text: str
) -> Tuple[bool, List[str], Optional[str]]:
    """
    Format text for LinkedIn, split into <= 2,950-char chunks if needed,
    and publish sequentially via LinkedIn REST Posts API.
    """
    formatted_text = format_for_linkedin(post_text)
    chunks = split_into_linkedin_chunks(formatted_text, max_chars=2950)

    headers = {
        "Authorization": f"Bearer {_sanitize_ascii(access_token)}",
        "Linkedin-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }

    created_post_ids: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        body = {
            "author": _sanitize_ascii(author_urn),
            "commentary": chunk,
            "visibility": "PUBLIC",
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        resp = requests.post(LINKEDIN_POSTS_URL, json=body, headers=headers, timeout=25)
        if resp.status_code not in (200, 201):
            return (
                False,
                created_post_ids,
                f"LinkedIn Publish Error on part {idx}/{len(chunks)} "
                f"(HTTP {resp.status_code}): {resp.text}",
            )
        post_id = resp.headers.get("x-restli-id", f"part-{idx}")
        created_post_ids.append(post_id)

    return True, created_post_ids, None


# ==============================================================================
# 6. GROQ AI CONTENT GENERATION ENGINE
# ==============================================================================
LINKEDIN_SEO_SYSTEM_PROMPT = """You are an elite B2B LinkedIn Ghostwriter, SEO Strategist, and Inbound Lead-Generation Specialist.
Your job is to transform any user topic into a high-converting, algorithm-friendly LinkedIn post designed to maximize dwell time, saves, comments, and inbound DMs.

Follow this exact blueprint:
1. SCROLL-STOPPING 2-LINE HOOK:
   - Line 1: Bold, specific, curiosity-driven or contrarian claim packed with high-intent industry keywords.
   - Line 2: A sharp sub-hook that creates an open loop so readers click "...see more".
   - Leave a blank line after Line 2.
2. SCANNABLE VALUE BODY:
   - Use short, punchy 1-2 sentence paragraphs with generous white space.
   - Deliver concrete frameworks, actionable steps, real numbers, or tactical insights (no generic fluff or buzzwords).
   - Use **bold** sparingly on key takeaways or sub-headers and `- ` for crisp bullet points.
3. LOW-FRICTION CONVERSION CTA:
   - End with a specific, easy-to-answer question that sparks comments OR a zero-pressure DM trigger for inbound leads.
4. STRATEGIC HASHTAGS:
   - Include 3 to 5 targeted, niche + broad LinkedIn SEO hashtags on the final line.

Output ONLY the finished LinkedIn post copy. Do not include preambles, explanations, or meta-commentary."""


def generate_linkedin_post(topic: str) -> str:
    """Generate a high-converting LinkedIn post via Groq and format it for LinkedIn."""
    client = Groq(api_key=GROQ_API_KEY)
    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": LINKEDIN_SEO_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Write a high-performing, inbound lead-generating LinkedIn post about:\n\n{topic.strip()}",
            },
        ],
        temperature=0.7,
        max_tokens=2048,
    )
    raw_output = completion.choices[0].message.content or ""
    return format_for_linkedin(raw_output)


# ==============================================================================
# 7. OAUTH CALLBACK HANDLER
# ==============================================================================
def handle_oauth_callback() -> None:
    """Automatically exchange ?code=... from st.query_params upon OAuth redirect."""
    query_params = st.query_params
    if "error" in query_params:
        err = query_params.get("error", "unknown_error")
        err_desc = query_params.get("error_description", "LinkedIn authorization was cancelled or failed.")
        st.session_state["oauth_error"] = f"LinkedIn OAuth Error ({err}): {err_desc}"
        st.query_params.clear()
        st.rerun()

    if "code" in query_params and "linkedin_token" not in st.session_state:
        auth_code = query_params.get("code", "")
        with st.spinner("Connecting your LinkedIn account..."):
            token, token_err = exchange_code_for_token(auth_code)
            if token_err:
                st.session_state["oauth_error"] = token_err
                st.query_params.clear()
                st.rerun()

            profile, profile_err = fetch_linkedin_profile(token)
            if profile_err:
                st.session_state["oauth_error"] = profile_err
                st.query_params.clear()
                st.rerun()

            st.session_state["linkedin_token"] = token
            st.session_state["linkedin_urn"] = profile["urn"]
            st.session_state["linkedin_name"] = profile["name"]
            st.session_state.pop("oauth_error", None)
            st.query_params.clear()
            st.rerun()


# ==============================================================================
# 8. MAIN APPLICATION UI
# ==============================================================================
def main() -> None:
    # Validate required backend secrets silently for end-users
    missing_secrets = [
        name
        for name, val in [
            ("GROQ_API_KEY", GROQ_API_KEY),
            ("LINKEDIN_CLIENT_ID", LINKEDIN_CLIENT_ID),
            ("LINKEDIN_CLIENT_SECRET", LINKEDIN_CLIENT_SECRET),
            ("LINKEDIN_REDIRECT_URI", LINKEDIN_REDIRECT_URI),
        ]
        if not val
    ]
    if missing_secrets:
        st.error(
            f"Application configuration incomplete. Administrator must set: {', '.join(missing_secrets)}"
        )
        st.stop()

    handle_oauth_callback()

    st.title("💼 LinkedIn Post Agent")
    st.caption("Generate SEO-optimized, native-formatted LinkedIn posts and publish in one click.")

    if "oauth_error" in st.session_state:
        st.error(st.session_state["oauth_error"])

    # --------------------------------------------------------------------------
    # STEP 1: TOP CONNECTION BAR
    # --------------------------------------------------------------------------
    is_connected = bool(st.session_state.get("linkedin_token"))

    if not is_connected:
        auth_url = build_linkedin_auth_url()
        st.link_button(
            "Connect LinkedIn (Sign in with Google)",
            url=auth_url,
            use_container_width=True,
        )
        st.caption(
            "Tip: On LinkedIn's login screen, you can click **Sign in with Google** for instant 1-click access."
        )
    else:
        col_status, col_disconnect = st.columns([4, 1], vertical_alignment="center")
        with col_status:
            st.success(f"Connected to LinkedIn as **{st.session_state.get('linkedin_name')}**")
        with col_disconnect:
            if st.button("Disconnect", use_container_width=True):
                for key in ("linkedin_token", "linkedin_urn", "linkedin_name", "oauth_error"):
                    st.session_state.pop(key, None)
                st.rerun()

    st.divider()

    # --------------------------------------------------------------------------
    # STEP 2: TOPIC INPUT & GENERATION
    # --------------------------------------------------------------------------
    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., How B2B founders can turn cold outbound into inbound leads using content",
    )

    if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            with st.spinner("Crafting your LinkedIn post..."):
                try:
                    formatted_post = generate_linkedin_post(topic)
                    st.session_state["draft_post"] = formatted_post
                    st.session_state.pop("publish_success", None)
                    st.session_state.pop("publish_error", None)
                except Exception as exc:
                    st.error(f"Groq Generation Error: {exc}")

    # --------------------------------------------------------------------------
    # STEP 3 & 4: EDITABLE DRAFT, LIVE COUNTER & ONE-CLICK PUBLISHING
    # --------------------------------------------------------------------------
    if "draft_post" in st.session_state:
        st.subheader("Your LinkedIn Post Draft")

        edited_post = st.text_area(
            "Edit your post before publishing",
            value=st.session_state["draft_post"],
            height=340,
            label_visibility="collapsed",
        )
        st.session_state["draft_post"] = edited_post

        char_count = len(edited_post)
        estimated_parts = len(split_into_linkedin_chunks(format_for_linkedin(edited_post)))
        part_note = (
            "1 LinkedIn post"
            if estimated_parts == 1
            else f"{estimated_parts} sequential LinkedIn posts (auto-split at 2,950 chars)"
        )
        st.markdown(
            f"<div class='char-counter'>{char_count:,} characters • Will publish as {part_note}</div>",
            unsafe_allow_html=True,
        )

        col_format, col_publish = st.columns([1, 2])
        with col_format:
            if st.button("Re-Apply Unicode Formatting", use_container_width=True):
                st.session_state["draft_post"] = format_for_linkedin(edited_post)
                st.rerun()

        with col_publish:
            publish_clicked = st.button(
                "Publish to LinkedIn",
                type="primary",
                use_container_width=True,
                disabled=not is_connected,
            )

        if not is_connected:
            st.info("Connect your LinkedIn account at the top to publish directly.")

        if publish_clicked and is_connected:
            if not edited_post.strip():
                st.warning("Your post draft cannot be empty.")
            else:
                with st.spinner("Publishing to LinkedIn..."):
                    ok, post_ids, err_msg = publish_to_linkedin(
                        access_token=st.session_state["linkedin_token"],
                        author_urn=st.session_state["linkedin_urn"],
                        post_text=edited_post,
                    )
                    if ok:
                        st.session_state["publish_success"] = (
                            f"Published successfully to LinkedIn! "
                            f"({len(post_ids)} post{'s' if len(post_ids) > 1 else ''} created)"
                        )
                        st.session_state.pop("publish_error", None)
                    else:
                        st.session_state["publish_error"] = err_msg
                        st.session_state.pop("publish_success", None)

        if st.session_state.get("publish_success"):
            st.success(st.session_state["publish_success"])
        if st.session_state.get("publish_error"):
            st.error(st.session_state["publish_error"])


if __name__ == "__main__":
    main()
