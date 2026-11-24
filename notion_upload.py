"""
Đưa bài giảng .md (kèm ảnh) lên Notion qua Notion API.

Cách dùng:
  1. Vào https://www.notion.so/my-integrations -> New integration -> copy "Internal Integration Secret".
  2. Trong Notion, mở trang cha muốn chứa bài giảng -> ... -> Connections -> thêm integration vừa tạo.
  3. Copy ID trang cha (32 ký tự cuối trên URL của trang).
  4. Chạy:
       set NOTION_TOKEN=ntn_xxx          (PowerShell: $env:NOTION_TOKEN="ntn_xxx")
       python notion_upload.py <ID_trang_cha> Chuan_hoa_du_lieu.md Feature_engineering.md Feature_selection.md
     Kiểm tra trước, không gửi gì lên Notion:
       python notion_upload.py --dry-run - Chuan_hoa_du_lieu.md
"""
import os, re, sys, json, time, mimetypes
import requests

API = "https://api.notion.com/v1"
VERSION = "2022-06-28"
TOKEN = os.environ.get("NOTION_TOKEN", "")
DRY = False


def headers(json_body=True):
    h = {"Authorization": f"Bearer {TOKEN}", "Notion-Version": VERSION}
    if json_body:
        h["Content-Type"] = "application/json"
    return h


def call(method, url, **kw):
    for lan in range(6):
        r = requests.request(method, url, timeout=120, **kw)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", 2 ** lan)))
            continue
        if not r.ok:
            raise SystemExit(f"Lỗi Notion {r.status_code}: {r.text[:500]}")
        return r.json()
    raise SystemExit("Notion bận quá lâu, thử lại sau.")


def tai_anh(duong_dan):
    """Upload ảnh lên Notion, trả về file_upload id."""
    if DRY:
        return "DRY-" + os.path.basename(duong_dan)
    ten = os.path.basename(duong_dan)
    loai = mimetypes.guess_type(ten)[0] or "image/png"
    up = call("POST", f"{API}/file_uploads", headers=headers(), json={"filename": ten, "content_type": loai})
    with open(duong_dan, "rb") as f:
        call("POST", f"{API}/file_uploads/{up['id']}/send", headers=headers(False), files={"file": (ten, f, loai)})
    return up["id"]


# ---------- rich text ----------
INLINE = re.compile(r"(\*\*(.+?)\*\*|`([^`]+)`|\[([^\]]+)\]\(([^)]+)\)|(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*]))")


def rt(text, bold=False, italic=False):
    out = []

    def add(s, **ann):
        for i in range(0, len(s), 1900):
            o = {"type": "text", "text": {"content": s[i:i + 1900]}}
            a = {k: v for k, v in ann.items() if k != "link" and v}
            if a:
                o["annotations"] = a
            if ann.get("link"):
                o["text"]["link"] = {"url": ann["link"]}
            out.append(o)

    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            add(text[pos:m.start()], bold=bold, italic=italic)
        if m.group(2) is not None:
            out.extend(rt(m.group(2), bold=True, italic=italic))
        elif m.group(3) is not None:
            add(m.group(3), code=True, bold=bold, italic=italic)
        elif m.group(4) is not None:
            url = m.group(5)
            add(m.group(4), bold=bold, italic=italic, link=url if url.startswith("http") else None)
        else:
            out.extend(rt(m.group(6), bold=bold, italic=True))
        pos = m.end()
    if pos < len(text):
        add(text[pos:], bold=bold, italic=italic)
    return out


def blk(kind, **body):
    return {"object": "block", "type": kind, kind: body}


# ---------- markdown -> blocks ----------
def chuyen(md_path):
    goc = os.path.dirname(os.path.abspath(md_path))
    dong = open(md_path, encoding="utf-8").read().splitlines()
    tieu_de, blocks, i = None, [], 0
    stack = []  # [(indent, block)] cho danh sách lồng nhau

    def them(b, indent=None):
        if indent is None:
            stack.clear()
            blocks.append(b)
            return
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if stack:
            cha = stack[-1][1]
            cha[cha["type"]].setdefault("children", []).append(b)
        else:
            blocks.append(b)
        stack.append((indent, b))

    while i < len(dong):
        s = dong[i]
        t = s.strip()
        if not t:
            i += 1
            continue
        if t.startswith("```"):
            lang = t[3:].strip() or "plain text"
            j = i + 1
            while j < len(dong) and not dong[j].strip().startswith("```"):
                j += 1
            code = "\n".join(dong[i + 1:j])
            them(blk("code", rich_text=rt(code) if False else [{"type": "text", "text": {"content": code[k:k + 1900]}} for k in range(0, max(len(code), 1), 1900)],
                     language={"py": "python"}.get(lang, lang)))
            i = j + 1
            continue
        if t == "$$":
            j = i + 1
            while j < len(dong) and dong[j].strip() != "$$":
                j += 1
            them(blk("equation", expression="\n".join(dong[i + 1:j]).strip()))
            i = j + 1
            continue
        if t.startswith("$$") and t.endswith("$$") and len(t) > 4:
            them(blk("equation", expression=t[2:-2].strip()))
            i += 1
            continue
        if re.fullmatch(r"-{3,}|\*{3,}", t):
            them(blk("divider"))
            i += 1
            continue
        m = re.match(r"(#{1,6})\s+(.*)", t)
        if m:
            cap = len(m.group(1))
            if cap == 1 and tieu_de is None:
                tieu_de = m.group(2)
            else:
                k = "heading_" + str(min(cap - 1, 3) if cap > 1 else 1)
                them(blk(k, rich_text=rt(m.group(2))))
            i += 1
            continue
        m = re.match(r"!\[(.*)\]\(([^)\s]+)\)\s*$", t)
        if m:
            cap_text, path = m.group(1), m.group(2)
            j = i + 1
            while j < len(dong) and not dong[j].strip():
                j += 1
            if j < len(dong) and re.match(r"\*Hình", dong[j].strip()):
                cap_text = dong[j].strip().strip("*")
                i = j
            if path.startswith("http"):
                them(blk("image", type="external", external={"url": path}, caption=rt(cap_text)))
            else:
                full = os.path.join(goc, path.replace("/", os.sep))
                if not os.path.exists(full):
                    raise SystemExit(f"Không thấy ảnh: {full}")
                them(blk("image", type="file_upload", file_upload={"id": tai_anh(full)}, caption=rt(cap_text)))
                print("  ảnh:", path)
            i += 1
            continue
        if t.startswith("|"):
            rows = []
            while i < len(dong) and dong[i].strip().startswith("|"):
                r = dong[i].strip().strip("|")
                cells = [c.strip() for c in r.split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            w = max(len(r) for r in rows)
            them(blk("table", table_width=w, has_column_header=True, has_row_header=False,
                     children=[blk("table_row", cells=[rt(c) for c in (r + [""] * (w - len(r)))]) for r in rows]))
            continue
        if t.startswith(">"):
            noi = []
            while i < len(dong) and dong[i].strip().startswith(">"):
                noi.append(dong[i].strip()[1:].strip())
                i += 1
            them(blk("quote", rich_text=rt("\n".join(noi))))
            continue
        m = re.match(r"(\s*)([-*+]|\d+\.)\s+(.*)", s)
        if m:
            indent = len(m.group(1).replace("\t", "    "))
            k = "numbered_list_item" if m.group(2)[0].isdigit() else "bulleted_list_item"
            them(blk(k, rich_text=rt(m.group(3))), indent=indent)
            i += 1
            continue
        # đoạn văn: gộp các dòng liền nhau
        doan = [t]
        i += 1
        while i < len(dong) and dong[i].strip() and not re.match(r"\s*(#|```|\$\$|\||>|!\[|[-*+]\s|\d+\.\s|-{3,})", dong[i]):
            doan.append(dong[i].strip())
            i += 1
        them(blk("paragraph", rich_text=rt(" ".join(doan))))
    return tieu_de or os.path.splitext(os.path.basename(md_path))[0], blocks


def tach_long(blocks):
    """Notion chỉ cho 2 cấp lồng trong 1 request: tách con của con ra để gửi sau."""
    con_sau = []
    for b in blocks:
        for c in b[b["type"]].get("children", []):
            if c["type"] != "table_row" and c[c["type"]].get("children"):
                con_sau.append(c)
    return con_sau


def gui_children(parent_id, blocks):
    for k in range(0, len(blocks), 90):
        phan = blocks[k:k + 90]
        hoan = {}
        for b in phan:
            for c in b[b["type"]].get("children", []):
                if c["type"] != "table_row" and c[c["type"]].get("children"):
                    hoan[id(c)] = c[c["type"]].pop("children")
        res = call("PATCH", f"{API}/blocks/{parent_id}/children", headers=headers(), json={"children": phan})
        # gắn lại cháu (cấp 3) nếu có
        if hoan:
            for b_gui, b_nhan in zip(phan, res["results"]):
                con_gui = b_gui[b_gui["type"]].get("children", [])
                if not con_gui:
                    continue
                ds = call("GET", f"{API}/blocks/{b_nhan['id']}/children", headers=headers())["results"]
                for cg, cn in zip(con_gui, ds):
                    if id(cg) in hoan:
                        gui_children(cn["id"], hoan[id(cg)])


def main():
    global DRY
    args = sys.argv[1:]
    if args and args[0] == "--dry-run":
        DRY = True
        args = args[1:]
    if len(args) < 2:
        print(__doc__)
        sys.exit(1)
    files = args[1:]
    m = re.search(r"([0-9a-fA-F]{32}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})",
                  args[0].split("?")[0])
    if not m and not DRY:
        raise SystemExit("Không đọc được ID trang từ: " + args[0] +
                         "\nHãy dán link thật của trang Notion, ví dụ https://www.notion.so/Giao-an-1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d")
    parent = m.group(1) if m else "-"
    if not DRY and not TOKEN:
        raise SystemExit("Chưa đặt biến môi trường NOTION_TOKEN.")
    for f in files:
        print("==", f)
        title, blocks = chuyen(f)
        if DRY:
            dem = {}
            for b in blocks:
                dem[b["type"]] = dem.get(b["type"], 0) + 1
            print("  tiêu đề:", title)
            print("  ", dem)
            continue
        page = call("POST", f"{API}/pages", headers=headers(), json={
            "parent": {"page_id": parent},
            "properties": {"title": {"title": [{"type": "text", "text": {"content": title}}]}}})
        gui_children(page["id"], blocks)
        print("  xong:", page.get("url"))


if __name__ == "__main__":
    main()
