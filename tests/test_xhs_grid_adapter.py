"""Unit tests for real Xiaomi 13 Xiaohongshu 2-column waterfall grid & detail page parsing."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_adapters import BilibiliGridAdapter, XiaohongshuGridAdapter, save_state
from social_agent import find_save_button
from ui_tree import parse

REAL_XHS_GRID_XML = """<hierarchy rotation="0">
  <node package="com.xingin.xhs" enabled="true" clickable="false" text="" content-desc="笔记 热点 马斯克居然真的发钱了 来自merlot_Jason 1014赞" bounds="[13,242][534,1163]"/>
  <node package="com.xingin.xhs" enabled="true" clickable="false" text="" content-desc="笔记  事实证明，被封过号的apple id将不能订阅任何账号的claude 来自jeecango 23赞" bounds="[546,242][1067,1170]"/>
  <node package="com.xingin.xhs" enabled="true" clickable="false" text="" content-desc="直播  连麦颜值打分 来自鳌烨传媒pvy 1.3万人观看" bounds="[13,2045][534,2276]"/>
  <node package="com.xingin.xhs" enabled="true" clickable="false" text="" content-desc="笔记  港科广28fall，有感兴趣的吗？ 来自问舟科技AI升学规划 13赞" bounds="[546,1814][1067,2276]"/>
</hierarchy>"""

REAL_XHS_DETAIL_XML = """<hierarchy rotation="0">
  <node package="com.xingin.xhs" resource-id="com.xingin.xhs:id/nickNameTV" enabled="true" clickable="false" text="jeecango" content-desc="" bounds="[246,174][406,221]"/>
  <node package="com.xingin.xhs" enabled="true" clickable="false" text="事实证明，被封过号的apple id将不能订阅任何账号的claude" content-desc="" bounds="[41,1757][1039,1924]"/>
  <node package="com.xingin.xhs" enabled="true" clickable="false" text="猜你想搜" content-desc="" bounds="[116,1969][268,2024]"/>
  <node package="com.xingin.xhs" enabled="true" clickable="true" text="说点什么..." content-desc="评论框" bounds="[41,2230][520,2329]"/>
  <node package="com.xingin.xhs" enabled="true" clickable="true" selected="false" text="" content-desc="收藏 6" bounds="[718,2202][905,2356]"/>
</hierarchy>"""


class TestXiaohongshuRealAdapter(unittest.TestCase):
    def test_extract_grid_cards_and_skip_live(self):
        adapter = XiaohongshuGridAdapter()
        nodes = parse(REAL_XHS_GRID_XML)
        self.assertFalse(adapter.is_detail_page(nodes, 1080, 2400))
        cards = adapter.extract_grid_cards(nodes, 1080, 2400)
        # 3 note cards extracted, 1 live card ('直播') automatically filtered out
        self.assertEqual(len(cards), 3)
        self.assertIn("马斯克", cards[0].title)
        self.assertEqual(cards[0].author, "merlot_Jason")
        self.assertIn("claude", cards[1].title.lower())
        self.assertEqual(cards[1].author, "jeecango")
        self.assertIn("港科广", cards[2].title)

    def test_parse_detail_page_and_ambiguous_save_state(self):
        adapter = XiaohongshuGridAdapter()
        nodes = parse(REAL_XHS_DETAIL_XML)
        self.assertTrue(adapter.is_detail_page(nodes, 1080, 2400))
        item = adapter.parse_feed_item(nodes, 1080, 2400)
        self.assertEqual(item.author, "jeecango")
        self.assertIn("claude", item.title.lower())
        self.assertNotIn("猜你想搜", item.caption)

        dec = find_save_button(nodes, 1080, 2400)
        self.assertEqual(dec.layer, "tree_rule")
        self.assertEqual(save_state(dec.node), "unknown")

    def test_search_controls_xhs_and_douyin(self):
        xhs_home = """<hierarchy rotation="0">
          <node package="com.xingin.xhs" class="android.widget.ImageView" enabled="true" clickable="true" text="" content-desc="搜索" bounds="[955,132][1055,232]"/>
        </hierarchy>"""
        xhs_search = """<hierarchy rotation="0">
          <node package="com.xingin.xhs" class="android.widget.EditText" enabled="true" clickable="true" focused="true" text="搜索, " content-desc="" bounds="[166,132][776,253]"/>
          <node package="com.xingin.xhs" class="android.widget.ImageView" enabled="true" clickable="true" text="" content-desc="拍照搜索" bounds="[798,165][853,220]"/>
          <node package="com.xingin.xhs" class="android.widget.Button" enabled="true" clickable="true" text="搜索" content-desc="" bounds="[910,132][992,253]"/>
        </hierarchy>"""
        adapter = XiaohongshuGridAdapter()
        entry = adapter.find_search_entry(parse(xhs_home), 1080, 2400)
        self.assertIsNotNone(entry)
        self.assertEqual(entry.center, (1005, 182))

        s_nodes = parse(xhs_search)
        edit = adapter.find_search_input(s_nodes, 1080, 2400)
        submit = adapter.find_search_submit(s_nodes, 1080, 2400)
        self.assertIsNotNone(edit)
        self.assertIsNotNone(submit)
        self.assertEqual(submit.center, (951, 192))

    def test_bilibili_grid_search_and_detail(self):
        bili_home = """<hierarchy rotation="0">
          <node package="tv.danmaku.bili" class="android.widget.LinearLayout" resource-id="tv.danmaku.bili:id/expand_search" enabled="true" clickable="true" text="" content-desc="Search bar, button" bounds="[195,135][793,228]"/>
          <node package="tv.danmaku.bili" class="android.view.ViewGroup" enabled="true" clickable="true" text="" content-desc="视频,关于AI“大肥鱼”你怎么看？,225.6K观看,7弹幕,时长0分钟40秒,UP主哔哩哔哩小管家," bounds="[546,1618][1067,2240]"/>
          <node package="tv.danmaku.bili" class="android.view.ViewGroup" enabled="true" clickable="true" text="" content-desc="竖版视频,端侧部署实测教程,51.2K观看,12弹幕,时长1分钟20秒,UP主极客湾," bounds="[13,352][534,973]"/>
        </hierarchy>"""
        bili_detail = """<hierarchy rotation="0">
          <node package="tv.danmaku.bili" class="android.widget.Button" resource-id="tv.danmaku.bili:id/frame_coin" enabled="true" clickable="true" text="382" content-desc="Coin，382个Coin" bounds="[438,1199][641,1359]"/>
          <node package="tv.danmaku.bili" class="android.widget.Button" resource-id="tv.danmaku.bili:id/frame_fav" enabled="true" clickable="true" selected="false" text="1501" content-desc="Favorite，1501个Favorite" bounds="[641,1199][844,1359]"/>
        </hierarchy>"""
        ad = BilibiliGridAdapter()
        h_nodes = parse(bili_home)
        self.assertFalse(ad.is_detail_page(h_nodes, 1080, 2400))
        self.assertIsNotNone(ad.find_search_entry(h_nodes, 1080, 2400))
        cards = ad.extract_grid_cards(h_nodes, 1080, 2400)
        self.assertEqual(len(cards), 2)
        self.assertEqual(cards[0].title, "端侧部署实测教程")
        self.assertEqual(cards[0].author, "极客湾")
        self.assertEqual(cards[1].title, "关于AI“大肥鱼”你怎么看？")
        self.assertEqual(cards[1].author, "哔哩哔哩小管家")

        d_nodes = parse(bili_detail)
        self.assertTrue(ad.is_detail_page(d_nodes, 1080, 2400))
        dec = find_save_button(d_nodes, 1080, 2400)
        self.assertEqual(dec.layer, "tree_rule")
        self.assertEqual(dec.point, (742, 1279))


if __name__ == "__main__":
    unittest.main()
