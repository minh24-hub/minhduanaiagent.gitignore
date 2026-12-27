"""
Ứng dụng web: Gia sư Toán AI lớp 10-11-12 (miễn phí).

Cần đặt CÙNG THƯ MỤC với file free_math_agent.py (chứa bộ công cụ toán và vòng lặp agent).
"""

import json
import os
import re

import streamlit as st
from openai import APIError, OpenAI, RateLimitError

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import free_math_agent as fma

st.set_page_config(page_title="Gia sư Toán AI 10-12", page_icon="🧮", layout="wide")

# --- Điều chỉnh agent cho giao diện web: cho phép LaTeX để hiển thị công thức đẹp ---
fma.SYSTEM_PROMPT = re.sub(
    r"Định dạng:.*",
    "Định dạng: Markdown; viết công thức bằng LaTeX trong $...$ (cùng dòng) hoặc $$...$$ (riêng dòng). "
    "TUYỆT ĐỐI không dùng \\( \\) hoặc \\[ \\] để bao công thức.",
    fma.SYSTEM_PROMPT,
)


def fix_latex(text: str) -> str:
    """Đổi \\[...\\] thành $$...$$ và \\(...\\) thành $...$ để Streamlit hiển thị được công thức."""
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: "\n$$" + m.group(1).strip() + "$$\n", text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: "$" + m.group(1).strip() + "$", text, flags=re.S)
    return text


# --- Ghi lại các lần agent gọi công cụ để hiện trong giao diện ---
_orig_run_tool = fma.__dict__.setdefault("_orig_run_tool", fma.run_tool)


def _logged_run_tool(name, args):
    result = _orig_run_tool(name, args)
    st.session_state.setdefault("tool_log", []).append((name, args, result))
    return result


fma.run_tool = _logged_run_tool

KEY_LINKS = {
    "groq": "console.groq.com/keys",
    "gemini": "aistudio.google.com/apikey",
    "openrouter": "openrouter.ai/keys",
    "ollama": "Cài Ollama (ollama.com) rồi chạy: ollama pull qwen2.5:7b — không cần key",
}

EXAMPLES = [
    "Giải phương trình x^2 - 5x + 6 = 0",
    "Giải phương trình log2(x) + log2(x-1) = 1",
    "Khảo sát hàm số y = (2x+1)/(x-1)",
    "Tính tích phân của x^2 từ 0 đến 3",
    "Giải phương trình 2sin(x) - 1 = 0 trên [0, 2π]",
    "Tính góc giữa hai vectơ (1,0) và (1,1)",
]


def get_secret(var: str) -> str:
    value = os.getenv(var)
    if value:
        return value.strip()
    try:
        secret_val = st.secrets.get(var, "")
        return str(secret_val).strip() if secret_val else ""
    except Exception:
        return ""


def get_default_provider_index(providers: list[str]) -> int:
    env_provider = (os.getenv("PROVIDER") or "").strip().lower()
    if env_provider in providers:
        return providers.index(env_provider)
    if "groq" in providers:
        return providers.index("groq")
    return 0


# ---------------------------------------------------------------------------
# Thanh bên: cấu hình
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Cấu hình")
provider_list = list(fma.PROVIDERS)
default_idx = get_default_provider_index(provider_list)
provider = st.sidebar.selectbox("Nhà cung cấp miễn phí", provider_list, index=default_idx)
base_url, key_var, default_model = fma.PROVIDERS[provider]

env_model = os.getenv("GROQ_MODEL") if provider == "groq" else os.getenv(f"{provider.upper()}_MODEL")
initial_model = (env_model or default_model).strip()
model = st.sidebar.text_input("Model", value=initial_model, key=f"model_{provider}")

saved_key = get_secret(key_var) if key_var else "ollama"
if key_var:
    if saved_key:
        api_key = saved_key
        st.sidebar.success(f"Đã tự nạp {key_var} từ môi trường/secrets.")
        with st.sidebar.expander("Đổi tạm API key trong phiên này"):
            override_key = st.text_input("Key ghi đè", value="", type="password", key=f"override_{provider}")
            if override_key.strip():
                api_key = override_key.strip()
    else:
        api_key = st.sidebar.text_input(f"API key ({key_var})", value="", type="password")
else:
    api_key = "ollama"
st.sidebar.caption(f"Lấy key: {KEY_LINKS.get(provider, '')}")

grade = st.sidebar.selectbox("Lớp", ["Tự động nhận biết", "Lớp 10", "Lớp 11", "Lớp 12"])

if st.sidebar.button("🗑️ Cuộc trò chuyện mới", use_container_width=True):
    st.session_state.history = []
    st.session_state.display = []
    st.rerun()

st.sidebar.info(
    "Mô hình miễn phí có giới hạn số lượt hỏi và có thể giải sai bài khó. "
    "Hãy đối chiếu đáp số với sách giáo khoa."
)

# ---------------------------------------------------------------------------
# Khu vực chat
# ---------------------------------------------------------------------------
st.title("🧮 Gia sư Toán AI — Lớp 10, 11, 12")
st.caption("Nhập đề bài, agent sẽ giải từng bước và dùng công cụ tính toán chính xác (SymPy).")

st.session_state.setdefault("history", [])
st.session_state.setdefault("display", [])


def show_tools(tools):
    if tools:
        with st.expander(f"🔧 Các phép tính agent đã dùng ({len(tools)})"):
            for name, args, result in tools:
                st.code(f"{name}({json.dumps(args, ensure_ascii=False)})\n→ {result}", language="text")


for m in st.session_state.display:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_tools(m.get("tools"))

if not st.session_state.display:
    st.write("**Thử một đề mẫu:**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

question = st.chat_input("Nhập đề toán, ví dụ: Giải bất phương trình x^2 - 4 > 0") or st.session_state.pop("pending", None)

if question:
    st.session_state.display.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            st.error(f"Chưa có API key. Thêm {key_var} vào file .env hoặc .streamlit/secrets.toml.")
            st.stop()

        text = question if grade.startswith("Tự động") else f"[Học sinh {grade.lower()}] {question}"
        checkpoint = len(st.session_state.history)
        st.session_state.history.append({"role": "user", "content": text})
        st.session_state.tool_log = []
        try:
            client = OpenAI(base_url=base_url, api_key=api_key)
            with st.spinner("Đang giải bài..."):
                answer = fix_latex(fma.run_agent(client, model, st.session_state.history))
            tools = list(st.session_state.tool_log)
            st.markdown(answer)
            show_tools(tools)
            st.session_state.display.append({"role": "assistant", "content": answer, "tools": tools})
        except RateLimitError:
            del st.session_state.history[checkpoint:]
            st.warning("Đã chạm giới hạn miễn phí (429). Đợi một lát rồi thử lại, hoặc đổi nhà cung cấp ở thanh bên.")
        except APIError as e:
            del st.session_state.history[checkpoint:]
            st.error(f"Lỗi API: {e}")