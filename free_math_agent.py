"""
AI Agent giải Toán THPT (lớp 10-12) - CHẠY MIỄN PHÍ.

Dùng giao diện OpenAI-compatible nên đổi được giữa nhiều nhà cung cấp miễn phí:
    groq        https://console.groq.com/keys        (mặc định, nhanh, không cần thẻ)
    gemini      https://aistudio.google.com/apikey
    openrouter  https://openrouter.ai/keys
    ollama      chạy ngay trên máy bạn, không cần key, không giới hạn

Cài đặt:
    pip install openai sympy python-dotenv

Chạy (PowerShell), ví dụ với Groq:
    $env:PROVIDER="groq"
    $env:GROQ_API_KEY="key-cua-ban"
    python free_math_agent.py

Đổi model nếu model mặc định bị gỡ:   $env:MODEL="ten-model"
Lệnh trong lúc chat:  /clear = xoá lịch sử,  exit = thoát
"""
import json
import os
import re

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

try:  # đọc ANTHROPIC_API_KEY từ file .env nếu có
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MAX_STEPS = 12

# ---------------------------------------------------------------------------
# 1. Đọc biểu thức toán học từ chuỗi
# ---------------------------------------------------------------------------

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

LOCALS = {
    "pi": sp.pi, "e": sp.E, "oo": sp.oo, "inf": sp.oo,
    "sqrt": sp.sqrt, "abs": sp.Abs, "exp": sp.exp,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "ln": sp.log, "log": sp.log, "lg": lambda v: sp.log(v, 10),
}


def P(text: str):
    """Chuyển chuỗi (vd '2x^2 - 3x + 1', 'sin(x)/x') thành biểu thức SymPy."""
    text = str(text).replace("√", "sqrt").replace("π", "pi").replace("−", "-")
    text = text.replace("×", "*").replace("÷", "/")
    if re.search(r"__|import|exec|eval|open|lambda|os\.|sys\.", text):
        raise ValueError("Biểu thức chứa ký tự không được phép")
    return parse_expr(text, local_dict=LOCALS, transformations=TRANSFORMS)


def parse_eq(text: str):
    if "=" in text:
        left, right = text.split("=", 1)
        return sp.Eq(P(left), P(right))
    return sp.Eq(P(text), 0)


def numeric(value, digits=8):
    try:
        return str(sp.N(value, digits))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 2. Các công cụ toán học
# ---------------------------------------------------------------------------

def _fallback_solve(eq, v, domain):
    """Dự phòng cho phương trình logarit/mũ: tìm ứng viên rồi thử lại vào phương trình gốc."""
    expr = eq.lhs - eq.rhs
    vp = sp.Symbol(v.name, positive=True)
    candidates = set()
    for e in (expr, sp.expand_log(expr, force=True)):
        try:
            candidates |= set(sp.solve(e.subs(v, vp), vp))
        except Exception:
            pass
    good = []
    for c in candidates:
        try:
            val = sp.N(expr.subs(v, c), 15)
            if val.is_real and abs(val) < 1e-9 and c in domain:
                good.append(sp.simplify(c))
        except Exception:
            pass
    return sp.FiniteSet(*good) if good else None


def solve_equation(equation: str, variable: str = "x", interval: str = ""):
    """Giải phương trình (đa thức, phân thức, căn, mũ, log, lượng giác) hoặc hệ (cách nhau bằng ';')."""
    parts = [p.strip() for p in equation.split(";") if p.strip()]
    if len(parts) > 1:
        eqs = [parse_eq(p) for p in parts]
        symbols = sorted(set().union(*[e.free_symbols for e in eqs]), key=str)
        sols = sp.solve(eqs, symbols, dict=True)
        return {"nghiem_he": [{str(k): str(v) for k, v in s.items()} for s in sols]}

    v = sp.Symbol(variable)
    eq = parse_eq(parts[0])
    domain = sp.S.Reals
    if interval:
        a, b = interval.split(",")
        domain = sp.Interval(P(a), P(b))
    sol = sp.solveset(eq, v, domain=domain)
    if isinstance(sol, sp.ConditionSet):
        sol = _fallback_solve(eq, v, domain) or sol
    out = {"tap_nghiem": str(sol), "nhan_tu_hoa_ve_trai": str(sp.factor(eq.lhs - eq.rhs))}
    if isinstance(sol, sp.FiniteSet):
        out["gia_tri_gan_dung"] = [numeric(s) for s in sol]
    return out


def solve_inequality(inequality: str, variable: str = "x"):
    """Giải bất phương trình hoặc hệ bất phương trình (cách nhau bằng ';')."""
    v = sp.Symbol(variable)
    result = sp.S.Reals
    for part in inequality.replace("≤", "<=").replace("≥", ">=").split(";"):
        rel = P(part.strip())
        try:
            sol = sp.solve_univariate_inequality(rel, v, relational=False)
        except Exception:
            sol = sp.solve(rel, v)
        result = sp.Intersection(result, sol) if isinstance(sol, sp.Set) else sol
    return {"tap_nghiem": str(result)}


def transform_expression(expression: str, operation: str = "simplify"):
    """Biến đổi: simplify, factor, expand, trigsimp, together, apart."""
    ops = {"simplify": sp.simplify, "factor": sp.factor, "expand": sp.expand,
           "trigsimp": sp.trigsimp, "together": sp.together, "apart": sp.apart}
    if operation not in ops:
        return {"loi": f"operation phải là một trong {list(ops)}"}
    return {"ket_qua": str(ops[operation](P(expression)))}


def evaluate(expression: str, digits: int = 10):
    """Tính giá trị biểu thức số (chính xác và gần đúng)."""
    value = P(expression)
    return {"chinh_xac": str(sp.simplify(value)), "gan_dung": numeric(value, digits)}


def derivative(expression: str, variable: str = "x", order: int = 1, point: str = ""):
    """Đạo hàm cấp n; nếu có point thì tính giá trị đạo hàm tại điểm đó."""
    v = sp.Symbol(variable)
    d = sp.diff(P(expression), v, order)
    out = {"dao_ham": str(sp.simplify(d))}
    if point:
        out["gia_tri_tai_diem"] = str(sp.simplify(d.subs(v, P(point))))
    return out


def integral(expression: str, variable: str = "x", lower: str = "", upper: str = ""):
    """Nguyên hàm (bất định) hoặc tích phân xác định nếu có cận."""
    v = sp.Symbol(variable)
    f = P(expression)
    if lower != "" and upper != "":
        val = sp.integrate(f, (v, P(lower), P(upper)))
        return {"tich_phan": str(sp.simplify(val)), "gan_dung": numeric(val)}
    return {"nguyen_ham": str(sp.integrate(f, v)) + " + C"}


def limit(expression: str, variable: str, point: str, direction: str = "both"):
    """Giới hạn. point có thể là số, 'oo' (+vô cực) hoặc '-oo'. direction: '+', '-' hoặc 'both'."""
    v = sp.Symbol(variable)
    d = {"+": "+", "-": "-", "both": "+-"}.get(direction, "+-")
    return {"gioi_han": str(sp.limit(P(expression), v, P(point), d))}


def analyze_function(expression: str, variable: str = "x"):
    """Khảo sát hàm số: TXĐ, đạo hàm, điểm tới hạn, cực trị, tiệm cận."""
    v = sp.Symbol(variable)
    f = P(expression)
    out = {}
    try:
        out["tap_xac_dinh"] = str(sp.continuous_domain(f, v, sp.S.Reals))
    except Exception:
        pass
    d1 = sp.diff(f, v)
    out["dao_ham"] = str(sp.simplify(d1))
    crit = sp.solveset(d1, v, sp.S.Reals)
    out["diem_toi_han"] = str(crit)
    if isinstance(crit, sp.FiniteSet):
        d2 = sp.diff(d1, v)
        points = []
        for c in crit:
            s2 = sp.simplify(d2.subs(v, c))
            kind = "cực tiểu" if s2.is_positive else "cực đại" if s2.is_negative else "cần xét thêm dấu đạo hàm"
            points.append({"x": str(c), "y": str(sp.simplify(f.subs(v, c))), "loai": kind})
        out["cuc_tri"] = points
    for name, pt in (("gioi_han_+oo", sp.oo), ("gioi_han_-oo", -sp.oo)):
        try:
            out[name] = str(sp.limit(f, v, pt))
        except Exception:
            pass
    try:
        out["diem_gian_doan_tiem_can_dung"] = str(sp.singularities(f, v))
    except Exception:
        pass
    return out


def combinatorics(kind: str, n: int, k: int = 0):
    """kind: 'hoan_vi' (n!), 'chinh_hop' (A_n^k), 'to_hop' (C_n^k)."""
    if kind == "hoan_vi":
        return {"ket_qua": str(sp.factorial(n))}
    if kind == "chinh_hop":
        return {"ket_qua": str(sp.ff(n, k))}
    if kind == "to_hop":
        return {"ket_qua": str(sp.binomial(n, k))}
    return {"loi": "kind phải là hoan_vi, chinh_hop hoặc to_hop"}


def sequence(kind: str, a1: str, d_or_q: str, n: int):
    """Cấp số cộng ('cap_so_cong', công sai d) hoặc cấp số nhân ('cap_so_nhan', công bội q)."""
    a, r = P(a1), P(d_or_q)
    if kind == "cap_so_cong":
        return {"u_n": str(sp.simplify(a + (n - 1) * r)),
                "S_n": str(sp.simplify(n * (2 * a + (n - 1) * r) / 2))}
    if kind == "cap_so_nhan":
        sn = n * a if r == 1 else a * (1 - r**n) / (1 - r)
        out = {"u_n": str(sp.simplify(a * r ** (n - 1))), "S_n": str(sp.simplify(sn))}
        if abs(r) < 1:
            out["tong_vo_han"] = str(sp.simplify(a / (1 - r)))
        return out
    return {"loi": "kind phải là cap_so_cong hoặc cap_so_nhan"}


def _vec(text: str):
    return sp.Matrix([P(t) for t in text.split(",")])


def _show(r):
    if isinstance(r, sp.MatrixBase):
        return [str(sp.simplify(i)) for i in r]
    return str(sp.simplify(r))


def vector_op(operation: str, a: str, b: str = ""):
    """Vectơ/điểm trong Oxy, Oxyz (nhập 'x,y,z'). operation: norm, dot, cross, add, sub,
    angle_deg, distance (khoảng cách 2 điểm), midpoint (trung điểm)."""
    A = _vec(a)
    B = _vec(b) if b else None
    ops = {
        "norm": lambda: sp.sqrt(A.dot(A)),
        "dot": lambda: A.dot(B),
        "cross": lambda: A.cross(B),
        "add": lambda: A + B,
        "sub": lambda: A - B,
        "angle_deg": lambda: sp.acos(A.dot(B) / (sp.sqrt(A.dot(A)) * sp.sqrt(B.dot(B)))) * 180 / sp.pi,
        "distance": lambda: sp.sqrt((A - B).dot(A - B)),
        "midpoint": lambda: (A + B) / 2,
    }
    if operation not in ops:
        return {"loi": f"operation phải là một trong {list(ops)}"}
    r = ops[operation]()
    out = {"ket_qua": _show(r)}
    if not isinstance(r, sp.MatrixBase):
        out["gan_dung"] = numeric(r)
    return out


def distance_point_plane(point: str, plane: str):
    """Khoảng cách từ điểm 'x0,y0,z0' đến mặt phẳng ax+by+cz+d=0 (nhập plane = 'a,b,c,d')."""
    p, q = _vec(point), _vec(plane)
    r = abs(q[0] * p[0] + q[1] * p[1] + q[2] * p[2] + q[3]) / sp.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
    return {"khoang_cach": str(sp.simplify(r)), "gan_dung": numeric(r)}


TOOL_FUNCTIONS = {
    f.__name__: f
    for f in (solve_equation, solve_inequality, transform_expression, evaluate, derivative,
              integral, limit, analyze_function, combinatorics, sequence, vector_op,
              distance_point_plane)
}


def run_tool(name: str, args: dict) -> str:
    func = TOOL_FUNCTIONS.get(name)
    if not func:
        return f"Không có tool {name}"
    try:
        return json.dumps(func(**args), ensure_ascii=False)
    except Exception as e:
        return f"Lỗi khi tính: {e}. Hãy kiểm tra lại cú pháp biểu thức rồi thử lại."


# ---------------------------------------------------------------------------
# 3. Mô tả tool cho Claude
# ---------------------------------------------------------------------------

def _tool(name, desc, props, required):
    return {
        "name": name,
        "description": desc,
        "input_schema": {
            "type": "object",
            "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
            "required": required,
        },
    }


SYNTAX = "Cú pháp: dùng ^ cho luỹ thừa, sqrt(), sin(), cos(), tan(), ln(), log(), pi, abs(), vd '2x^2-3x+1'."

TOOLS = [
    _tool("solve_equation", "Giải phương trình hoặc hệ phương trình (các phương trình cách nhau bằng dấu ';'). " + SYNTAX,
          {"equation": ("string", "Vd 'x^2-5x+6=0' hoặc 'x+y=3; x-y=1'"),
           "variable": ("string", "Tên ẩn, mặc định x"),
           "interval": ("string", "Khoảng nghiệm 'a,b' (vd '0,2*pi'), bỏ trống nếu tìm trên R")},
          ["equation"]),
    _tool("solve_inequality", "Giải bất phương trình / hệ bất phương trình (cách nhau bằng ';'). " + SYNTAX,
          {"inequality": ("string", "Vd 'x^2-4>0'"), "variable": ("string", "Tên ẩn, mặc định x")},
          ["inequality"]),
    _tool("transform_expression", "Rút gọn/phân tích nhân tử/khai triển biểu thức. " + SYNTAX,
          {"expression": ("string", "Biểu thức"),
           "operation": ("string", "simplify, factor, expand, trigsimp, together hoặc apart")},
          ["expression"]),
    _tool("evaluate", "Tính giá trị biểu thức số (chính xác và gần đúng). " + SYNTAX,
          {"expression": ("string", "Biểu thức số"), "digits": ("integer", "Số chữ số có nghĩa")},
          ["expression"]),
    _tool("derivative", "Tính đạo hàm cấp n, có thể tính tại một điểm. " + SYNTAX,
          {"expression": ("string", "Hàm số"), "variable": ("string", "Biến, mặc định x"),
           "order": ("integer", "Cấp đạo hàm, mặc định 1"), "point": ("string", "Điểm cần tính (tuỳ chọn)")},
          ["expression"]),
    _tool("integral", "Tính nguyên hàm (không có cận) hoặc tích phân xác định (có cận). " + SYNTAX,
          {"expression": ("string", "Hàm dưới dấu tích phân"), "variable": ("string", "Biến, mặc định x"),
           "lower": ("string", "Cận dưới"), "upper": ("string", "Cận trên")},
          ["expression"]),
    _tool("limit", "Tính giới hạn hàm số / dãy số (dãy số dùng biến n, điểm 'oo'). " + SYNTAX,
          {"expression": ("string", "Biểu thức"), "variable": ("string", "Biến"),
           "point": ("string", "Điểm tới: số, 'oo' hoặc '-oo'"),
           "direction": ("string", "'+', '-' hoặc 'both'")},
          ["expression", "variable", "point"]),
    _tool("analyze_function", "Khảo sát hàm số: TXĐ, đạo hàm, cực trị, giới hạn ở vô cực, tiệm cận đứng. " + SYNTAX,
          {"expression": ("string", "Hàm số y = f(x), chỉ nhập f(x)"), "variable": ("string", "Biến, mặc định x")},
          ["expression"]),
    _tool("combinatorics", "Hoán vị, chỉnh hợp, tổ hợp.",
          {"kind": ("string", "hoan_vi, chinh_hop hoặc to_hop"), "n": ("integer", "n"), "k": ("integer", "k")},
          ["kind", "n"]),
    _tool("sequence", "Cấp số cộng / cấp số nhân: số hạng thứ n, tổng n số hạng, tổng vô hạn.",
          {"kind": ("string", "cap_so_cong hoặc cap_so_nhan"), "a1": ("string", "Số hạng đầu"),
           "d_or_q": ("string", "Công sai d hoặc công bội q"), "n": ("integer", "n")},
          ["kind", "a1", "d_or_q", "n"]),
    _tool("vector_op", "Tính toán vectơ/toạ độ trong Oxy, Oxyz. Nhập vectơ dạng 'x,y' hoặc 'x,y,z'.",
          {"operation": ("string", "norm, dot, cross, add, sub, angle_deg, distance, midpoint"),
           "a": ("string", "Vectơ/điểm thứ nhất"), "b": ("string", "Vectơ/điểm thứ hai (nếu cần)")},
          ["operation", "a"]),
    _tool("distance_point_plane", "Khoảng cách từ điểm đến mặt phẳng ax+by+cz+d=0 trong Oxyz.",
          {"point": ("string", "'x0,y0,z0'"), "plane": ("string", "'a,b,c,d'")},
          ["point", "plane"]),
]

SYSTEM_PROMPT = """Bạn là gia sư Toán THPT Việt Nam, giải bài cho học sinh lớp 10, 11, 12 theo chương trình GDPT hiện hành.

Quy trình:
1. Xác định lớp/chủ đề của bài (đại số, hàm số, lượng giác, mũ-logarit, giới hạn, đạo hàm, tích phân, tổ hợp-xác suất, dãy số, vectơ-toạ độ, ...).
2. Lập kế hoạch giải ngắn gọn, ghi rõ điều kiện xác định nếu có.
3. LUÔN dùng tool cho các phép tính phức tạp (giải phương trình, đạo hàm, tích phân, giới hạn, ...) thay vì tự tính nhẩm; có thể gọi nhiều tool liên tiếp. Nếu tool báo lỗi cú pháp, sửa biểu thức rồi thử lại.
4. Trình bày lời giải từng bước, rõ ràng, đúng cách trình bày của học sinh THPT, rồi kết luận đáp số.
5. Kiểm tra lại nghiệm/điều kiện (loại nghiệm ngoại lai nếu có).

Định dạng: văn bản thuần, không dùng LaTeX. Viết x^2, sqrt(x), pi, ký hiệu ≤ ≥ ∈ ∞ ... cho dễ đọc trong terminal.
Với bài hình học không gian, ưu tiên cách giải bằng toạ độ hoá/vectơ để dùng được tool. Nếu đề thiếu dữ kiện hoặc mơ hồ, hỏi lại một câu ngắn.
Trả lời bằng tiếng Việt."""


# ---------------------------------------------------------------------------
# 4. Cấu hình nhà cung cấp miễn phí
# ---------------------------------------------------------------------------

# tên: (base_url, tên biến môi trường chứa key, model mặc định)
# Tên model miễn phí thay đổi thường xuyên - nếu báo lỗi model, hãy đặt biến MODEL.
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter/free"),
    "ollama": ("http://localhost:11434/v1", "", "qwen2.5:7b"),
}

# Chuyển định dạng tool sang chuẩn OpenAI
OPENAI_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
    for t in TOOLS
]


# ---------------------------------------------------------------------------
# 5. Vòng lặp agent
# ---------------------------------------------------------------------------

def run_agent(client, model: str, messages: list) -> str:
    for _ in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            tools=OPENAI_TOOLS,
            max_tokens=2048,
        )
        msg = response.choices[0].message
        entry = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        messages.append(entry)

        if not msg.tool_calls:
            return msg.content or "(không có nội dung trả lời)"

        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            print(f"  [tool] {tc.function.name}({json.dumps(args, ensure_ascii=False)})")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": run_tool(tc.function.name, args),
            })

    return "Agent đã đạt giới hạn số bước mà chưa hoàn thành. Hãy thử chia nhỏ bài toán."


def main():
    from openai import APIError, OpenAI, RateLimitError

    provider = os.getenv("PROVIDER", "groq").lower()
    if provider not in PROVIDERS:
        raise SystemExit(f"PROVIDER phải là một trong: {', '.join(PROVIDERS)}")
    base_url, key_var, default_model = PROVIDERS[provider]
    api_key = os.getenv(key_var) if key_var else "ollama"
    if not api_key:
        raise SystemExit(f"Chưa đặt biến môi trường {key_var}. Xem hướng dẫn ở đầu file.")
    model = os.getenv("MODEL", default_model)

    client = OpenAI(base_url=base_url, api_key=api_key)
    print(f"=== Agent giải Toán lớp 10-11-12 (miễn phí: {provider} / {model}) ===")
    print("Nhập đề bài. /clear để xoá lịch sử, exit để thoát.\n")

    messages = []
    while True:
        text = input("Đề bài: ").strip()
        if text.lower() in {"exit", "quit", "thoat"}:
            break
        if text == "/clear":
            messages = []
            print("Đã xoá lịch sử.\n")
            continue
        if not text:
            continue

        checkpoint = len(messages)
        messages.append({"role": "user", "content": text})
        try:
            print("\n" + run_agent(client, model, messages) + "\n")
        except RateLimitError:
            del messages[checkpoint:]
            print("\nĐã chạm giới hạn miễn phí (429). Đợi một lát rồi thử lại, hoặc đổi PROVIDER.\n")
        except APIError as e:
            del messages[checkpoint:]
            print(f"\nLỗi API: {e}\n")


if __name__ == "__main__":
    main()
