"""
Structured App Adapters for Chinese Social Media Apps (version-resilient, geometry + semantics).

Supports two core interaction paradigms:
  1. FeedAdapter (vertical full-screen swipe feed): Douyin, Kuaishou
  2. GridAdapter (2-column waterfall card grid -> tap detail -> save -> back): Xiaohongshu, Bilibili
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from ui_tree import Node, candidates

# Known UI button/chrome noise phrases that should never be treated as content captions
_CHROME_NOISE = (
    "未点赞", "已点赞", "喜欢", "评论", "收藏", "分享", "拍同款", "关注", "已关注",
    "首页", "朋友", "消息", "我", "商城", "团购", "同城", "推荐", "直播", "经验",
    "搜索", "返回", "更多", "视频", "按钮", "展开", "收起", "音乐，", "购物",
    "发现", "附近", "市集", "动态", "我的", "热门", "番剧",
)

_LIVE_MARKERS = ("点击进入直播间", "正在直播", "进入直播间", "直播中")
_AD_MARKERS = ("广告", "赞助", "立即下载", "立即打开", "了解详情", "点击查看详情", "去看看")


@dataclass
class ContentItem:
    """Structured representation of a single video/note currently on screen."""
    app_mode: str                   # "feed" or "detail"
    author: str = ""
    title: str = ""
    caption: str = ""
    music: str = ""
    is_live: bool = False
    is_ad: bool = False
    extra_texts: List[str] = field(default_factory=list)

    def to_prompt_text(self) -> str:
        """Compact, noise-free summary for fast L2 pure-text LLM judgment."""
        parts = []
        if self.title:
            parts.append(f"标题: {self.title[:100]}")
        if self.caption:
            parts.append(f"正文与标签: {self.caption[:200]}")
        if self.author:
            parts.append(f"作者: {self.author[:40]}")
        if self.music:
            parts.append(f"背景音乐: {self.music[:50]}")
        if not parts and self.extra_texts:
            parts.append("屏幕文字: " + " | ".join(self.extra_texts[:6])[:160])
        return "\n".join(parts) if parts else "(无文字信息)"

    def searchable_texts(self) -> List[str]:
        """Content-focused texts for keyword matching (excludes UI chrome noise)."""
        out = [x for x in (self.title, self.caption, self.music) if x]
        # Keep author as lowest-priority fallback only when title & caption are both empty
        if not out and self.author:
            out.append(self.author)
        if not out:
            out.extend(self.extra_texts[:6])
        return out


@dataclass
class GridCard:
    """A single selectable card in a 2-column waterfall feed (e.g., Xiaohongshu / Bilibili)."""
    index: int
    title: str
    author: str
    center: Tuple[int, int]
    bounds: Tuple[int, int, int, int]
    node: Node

    def summary(self) -> str:
        if self.author:
            return f"{self.title[:50]} (作者:{self.author[:20]})"
        return self.title[:60]


def _is_chrome_noise(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    if t.isdigit() or (len(t) <= 6 and any(t.endswith(u) for u in ("万", "w", "W", "k", "K"))):
        return True
    if any(t == kw or t.startswith(kw) for kw in _CHROME_NOISE):
        return True
    if t.endswith("，按钮") or t.endswith(",按钮"):
        return True
    return False


def save_state(node: Optional[Node]) -> str:
    """
    Tri-state favorite status:
      - "saved": explicit evidence of active/saved state
      - "unsaved": explicit evidence of inactive/unsaved state (e.g. '未收藏'/'未选中' or checkable & unchecked)
      - "unknown": ambiguous label (e.g. plain '收藏 128' without checked/selected semantics) — must not toggle
    """
    if node is None:
        return "unknown"
    if node.flag("selected") or node.flag("checked"):
        return "saved"
    joined = " ".join(node.labels())
    if any(k in joined for k in ("已收藏", "已选中", "取消收藏")):
        return "saved"
    if any(k in joined for k in ("未收藏", "未选中")):
        return "unsaved"
    if node.flag("checkable") and not node.flag("checked"):
        return "unsaved"
    return "unknown"


def is_already_saved(node: Optional[Node]) -> bool:
    """Detect active/saved state across Douyin ('已选中'), Xiaohongshu ('已收藏'), and standard selected/checked."""
    return save_state(node) == "saved"


class BaseAppAdapter:
    name: str = "generic"
    paradigm: str = "feed"  # "feed" or "grid"

    def parse_feed_item(self, nodes: Sequence[Node], width: int, height: int) -> ContentItem:
        raise NotImplementedError

    def extract_grid_cards(self, nodes: Sequence[Node], width: int, height: int) -> List[GridCard]:
        return []

    def is_detail_page(self, nodes: Sequence[Node], width: int, height: int) -> bool:
        return True

    def find_save_node(self, nodes: Sequence[Node], width: int, height: int) -> Optional[Node]:
        cands = candidates(nodes, width, height)
        # Prefer explicit save/collect labels
        hits = [
            c for c in cands
            if any(("收藏" in lbl) and ("收藏夹" not in lbl) for lbl in c.labels())
        ]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            # Prefer smallest actionable control
            return min(hits, key=lambda c: c.area)
        return None

    def find_search_entry(self, nodes: Sequence[Node], width: int, height: int) -> Optional[Node]:
        """Locate the top-bar search entry icon/button ('搜索' / 'Search'), excluding camera/voice search."""
        cands = candidates(nodes, width, height)
        exact: List[Node] = []
        fuzzy: List[Node] = []
        for c in cands:
            if c.bounds[1] >= height * 0.22:
                continue
            if "EditText" in c.attr.get("class", ""):
                continue
            rid = c.attr.get("resource-id", "").split("/")[-1].lower()
            labels = c.labels()
            if any(bad in lbl.lower() for lbl in labels for bad in ("拍照搜索", "语音搜索", "扫一扫", "识图", "camera", "voice")):
                continue
            if rid == "expand_search" or any(lbl.strip().lower() in ("搜索", "search", "search bar, button") for lbl in labels):
                exact.append(c)
            elif any(("搜索" in lbl) or ("search" in lbl.lower()) for lbl in labels):
                fuzzy.append(c)
        pool = exact or fuzzy
        return min(pool, key=lambda c: c.area) if pool else None

    def find_search_input(self, nodes: Sequence[Node], width: int, height: int) -> Optional[Node]:
        """Locate the top EditText search box on a search page."""
        hits = [
            n for n in nodes
            if n.flag("enabled")
            and n.area > 0
            and n.bounds[1] < height * 0.25
            and "EditText" in n.attr.get("class", "")
        ]
        if not hits:
            return None
        focused = [n for n in hits if n.flag("focused")]
        return focused[0] if focused else min(hits, key=lambda n: n.bounds[1])

    def find_search_submit(self, nodes: Sequence[Node], width: int, height: int) -> Optional[Node]:
        """Locate the top-right '搜索' / 'Search' submit button next to the search EditText."""
        cands = candidates(nodes, width, height)
        hits = [
            c for c in cands
            if c.bounds[1] < height * 0.22
            and c.center[0] >= width * 0.65
            and "EditText" not in c.attr.get("class", "")
            and (
                c.attr.get("resource-id", "").split("/")[-1].lower() == "action_search"
                or any(lbl.strip().lower() in ("搜索", "search") for lbl in c.labels())
            )
        ]
        return min(hits, key=lambda c: c.area) if hits else None


class DouyinFeedAdapter(BaseAppAdapter):
    """Geometry + semantics adapter for Douyin (com.ss.android.ugc.aweme) & Kuaishou."""
    name = "douyin"
    paradigm = "feed"

    def parse_feed_item(self, nodes: Sequence[Node], width: int, height: int) -> ContentItem:
        author = ""
        captions: List[str] = []
        music = ""
        is_live = False
        is_ad = False
        extra: List[str] = []

        for n in nodes:
            if n.attr.get("package") == "com.android.systemui":
                continue
            rid = n.attr.get("resource-id", "").split("/")[-1]
            text = n.attr.get("text", "").strip()
            desc = n.attr.get("content-desc", "").strip()
            x1, y1, x2, y2 = n.bounds

            combined = f"{text} {desc}"
            if any(m in combined for m in _LIVE_MARKERS):
                is_live = True
            if any(m in combined for m in _AD_MARKERS):
                is_ad = True

            # 1. Author detection: user_avatar content-desc or @username in bottom-left
            if rid == "user_avatar" and desc and not author:
                author = desc.lstrip("@").strip()
                continue
            if text.startswith("@") and len(text) <= 40 and x1 < width * 0.6 and y1 > height * 0.55:
                if not author:
                    author = text.lstrip("@").strip()
                continue

            # 2. Music detection (bottom-right spinning disc)
            if desc.startswith("音乐，") and not music:
                music = desc.replace("音乐，", "").replace("，按钮", "").strip()
                continue

            # 3. Skip right-hand action bar (x1 >= 0.80 * W) and top/bottom navigation bars
            if x1 >= width * 0.80 or y2 <= height * 0.12 or y1 >= height * 0.92:
                continue

            # 4. Caption / hashtags in main lower-left content area
            val = text or desc
            if val and not _is_chrome_noise(val):
                if y1 >= height * 0.50:
                    if val not in captions:
                        captions.append(val)
                elif val not in extra:
                    extra.append(val)

        return ContentItem(
            app_mode="feed",
            author=author,
            caption=" ".join(captions),
            music=music,
            is_live=is_live,
            is_ad=is_ad,
            extra_texts=extra,
        )

    def find_save_node(self, nodes: Sequence[Node], width: int, height: int) -> Optional[Node]:
        cands = candidates(nodes, width, height)
        # Douyin right-side action bar: x_center >= 0.75 * width, label contains "收藏"
        right_hits = [
            c for c in cands
            if c.center[0] >= width * 0.75
            and any("收藏" in lbl for lbl in c.labels())
        ]
        if right_hits:
            return min(right_hits, key=lambda c: c.area)
        return super().find_save_node(nodes, width, height)


class XiaohongshuGridAdapter(BaseAppAdapter):
    """Two-column waterfall grid + note detail adapter for Xiaohongshu (com.xingin.xhs)."""
    name = "xiaohongshu"
    paradigm = "grid"

    def is_detail_page(self, nodes: Sequence[Node], width: int, height: int) -> bool:
        """Detail page has a bottom bar '收藏' button (y >= 0.82 * H) or comment input '说点什么'."""
        for n in nodes:
            labels = " ".join(
                n.attr.get(k, "") for k in ("text", "content-desc")
            )
            if "说点什么" in labels:
                return True
            if n.actionable and n.bounds[1] >= height * 0.82 and "收藏" in labels:
                return True
        return False

    def extract_grid_cards(self, nodes: Sequence[Node], width: int, height: int) -> List[GridCard]:
        """
        Extract visible 2-column note cards from Xiaohongshu discovery/search waterfall grid.
        Supports both real Xiaomi 13 XHS (`clk=false`, `desc='笔记 ... 来自...'`) and clickable card containers.
        Automatically skips live-stream ('直播') and ad cards.
        """
        cards: List[GridCard] = []
        seen_titles = set()

        # Pass 1: Real Xiaohongshu waterfall cards carry structured content-desc ('笔记 ...' / '视频 ...')
        for n in nodes:
            if n.attr.get("package") == "com.android.systemui":
                continue
            x1, y1, x2, y2 = n.bounds
            cw, ch = x2 - x1, y2 - y1
            if not (width * 0.30 <= cw <= width * 0.56 and ch >= height * 0.14):
                continue
            if y1 < height * 0.08 or y2 > height * 0.96:
                continue
            desc = n.attr.get("content-desc", "").strip()
            if not desc:
                continue
            if desc.startswith("直播") or any(m in desc for m in _LIVE_MARKERS + _AD_MARKERS):
                continue
            if desc.startswith(("笔记", "视频")):
                body = desc[2:].strip()
                author = ""
                if " 来自" in body:
                    body, tail = body.rsplit(" 来自", 1)
                    author = tail.split()[0].strip()
                title = body.strip()
                if title and title not in seen_titles:
                    seen_titles.add(title)
                    cards.append(GridCard(len(cards), title, author, n.center, n.bounds, n))

        if cards:
            return sorted(cards, key=lambda c: (c.bounds[1], c.bounds[0]))

        # Pass 2: Fallback for clickable card containers (e.g. Bilibili or older XHS layouts)
        cands = candidates(nodes, width, height)
        for c in cands:
            x1, y1, x2, y2 = c.bounds
            cw, ch = x2 - x1, y2 - y1
            if not (width * 0.30 <= cw <= width * 0.56 and ch >= height * 0.14):
                continue
            if y1 < height * 0.10 or y2 > height * 0.93:
                continue
            raw_texts: List[str] = []
            queue = [c]
            while queue:
                cur = queue.pop(0)
                for k in ("text", "content-desc"):
                    v = cur.attr.get(k, "").strip()
                    if v and v not in raw_texts and not _is_chrome_noise(v):
                        raw_texts.append(v)
                queue.extend(cur.children)
            if not raw_texts:
                continue
            if any(m in " ".join(raw_texts) for m in _LIVE_MARKERS + _AD_MARKERS):
                continue
            title = raw_texts[0]
            author = raw_texts[1] if len(raw_texts) >= 2 and len(raw_texts[1]) <= 24 else ""
            if title in seen_titles:
                continue
            seen_titles.add(title)
            cards.append(GridCard(len(cards), title, author, c.center, c.bounds, c))
        return cards

    def parse_feed_item(self, nodes: Sequence[Node], width: int, height: int) -> ContentItem:
        """Parse a Xiaohongshu note detail page (title, body, tags, author)."""
        texts: List[str] = []
        author = ""
        is_ad = False
        _xhs_noise = ("猜你想搜", "不喜欢", "评论框", "说点什么", "图片,第", "共 ", "双指左划")

        for n in nodes:
            if n.attr.get("package") == "com.android.systemui":
                continue
            rid = n.attr.get("resource-id", "").split("/")[-1]
            x1, y1, x2, y2 = n.bounds
            t = n.attr.get("text", "").strip()
            d = n.attr.get("content-desc", "").strip()
            val = t or d
            if not val:
                continue
            if any(m in val for m in _AD_MARKERS):
                is_ad = True
            if rid == "nickNameTV" and t:
                author = t
                continue
            if any(val.startswith(p) or p in val for p in _xhs_noise):
                continue
            # Top author header bar (y between 4% and 14%)
            if not author and height * 0.04 <= y1 <= height * 0.14 and x1 < width * 0.65 and not _is_chrome_noise(val):
                author = val
                continue
            # Main note content area (exclude top header & bottom comment/like/save bar)
            if y1 < height * 0.14 or y1 >= height * 0.85:
                continue
            if not _is_chrome_noise(val) and val not in texts:
                texts.append(val)

        title = texts[0] if texts else ""
        caption = " ".join(texts[1:6]) if len(texts) > 1 else ""
        return ContentItem(
            app_mode="detail",
            author=author,
            title=title,
            caption=caption,
            is_ad=is_ad,
            extra_texts=texts[6:10],
        )

    def find_save_node(self, nodes: Sequence[Node], width: int, height: int) -> Optional[Node]:
        cands = candidates(nodes, width, height)
        # Xiaohongshu detail page: favorite star sits in bottom bar (y >= 0.82 * H)
        bottom_hits = [
            c for c in cands
            if c.bounds[1] >= height * 0.82
            and any("收藏" in lbl for lbl in c.labels())
        ]
        if bottom_hits:
            return min(bottom_hits, key=lambda c: c.area)
        return super().find_save_node(nodes, width, height)


class BilibiliGridAdapter(XiaohongshuGridAdapter):
    """Two-column video card grid + video detail adapter for Bilibili (tv.danmaku.bili)."""
    name = "bilibili"
    paradigm = "grid"

    def is_detail_page(self, nodes: Sequence[Node], width: int, height: int) -> bool:
        for n in nodes:
            rid = n.attr.get("resource-id", "").split("/")[-1].lower()
            if rid in ("frame_coin", "frame_fav"):
                return True
            labels = " ".join(n.attr.get(k, "") for k in ("text", "content-desc"))
            if any(k in labels for k in ("投币", "一键三连", "发条友善的评论", "个Coin", "个Favorite")):
                return True
        return super().is_detail_page(nodes, width, height)

    def extract_grid_cards(self, nodes: Sequence[Node], width: int, height: int) -> List[GridCard]:
        """Extract Bilibili 2-column video cards ('视频,...' / '竖版视频,...') with clean title & UP主."""
        import re as _re
        cards: List[GridCard] = []
        seen_titles = set()
        for n in nodes:
            if n.attr.get("package") == "com.android.systemui":
                continue
            x1, y1, x2, y2 = n.bounds
            cw, ch = x2 - x1, y2 - y1
            if not (width * 0.30 <= cw <= width * 0.56 and ch >= height * 0.14):
                continue
            if y1 < height * 0.08 or y2 > height * 0.96:
                continue
            desc = n.attr.get("content-desc", "").strip()
            if not desc:
                continue
            if desc.startswith("直播") or any(m in desc for m in _LIVE_MARKERS + _AD_MARKERS):
                continue
            if desc.startswith(("视频,", "竖版视频,", "视频，", "竖版视频，")):
                body = desc.split(",", 1)[1] if "," in desc else desc.split("，", 1)[1]
                author = ""
                m_up = _re.search(r"[,，](?:UP主|up主)([^,，]+)", body)
                if m_up:
                    author = m_up.group(1).strip()
                # Strip trailing metadata starting from views/danmaku/duration/UP主
                title = _re.split(r"[,，](?:[\d.]+[kKwW万亿]*观看|[-0-9.]+弹幕|时长|UP主|up主)", body, maxsplit=1)[0].strip()
                if title and title not in seen_titles:
                    seen_titles.add(title)
                    cards.append(GridCard(len(cards), title, author, n.center, n.bounds, n))
        if cards:
            return sorted(cards, key=lambda c: (c.bounds[1], c.bounds[0]))
        return super().extract_grid_cards(nodes, width, height)

    def find_save_node(self, nodes: Sequence[Node], width: int, height: int) -> Optional[Node]:
        cands = candidates(nodes, width, height)
        # Bilibili detail action row sits in mid-screen below the video player
        hits = [
            c for c in cands
            if height * 0.25 <= c.bounds[1] <= height * 0.85
            and (
                c.attr.get("resource-id", "").split("/")[-1].lower() == "frame_fav"
                or any(("收藏" in lbl) or ("favorite" in lbl.lower()) for lbl in c.labels())
            )
        ]
        if hits:
            return min(hits, key=lambda c: c.area)
        return super().find_save_node(nodes, width, height)


def get_adapter(package_name: str) -> BaseAppAdapter:
    if package_name in ("com.ss.android.ugc.aweme", "com.smile.gifmaker"):
        return DouyinFeedAdapter()
    if package_name == "com.xingin.xhs":
        return XiaohongshuGridAdapter()
    if package_name == "tv.danmaku.bili":
        return BilibiliGridAdapter()
    return DouyinFeedAdapter()
