package dev.pocketgui.bridge;

import android.app.Activity;
import android.os.Bundle;
import android.widget.TextView;

/** Shows whether the service is running. Exists mainly so the app has something to open. */
public final class StatusActivity extends Activity {
    private TextView text;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        text = new TextView(this);
        final int pad = (int) (24 * getResources().getDisplayMetrics().density);
        text.setPadding(pad, pad * 3, pad, pad);
        text.setTextSize(16);
        setContentView(text);
    }

    @Override
    protected void onResume() {
        super.onResume();
        final String state = TreeService.isConnected() ? "服务运行中" : "服务未运行";
        text.setText(state
                + "\n\n在电脑上运行 python a11y_bridge.py enable 开启，"
                + "或在 设置 → 无障碍 → 已下载的应用 中手动开启 PocketGUI Bridge。"
                + "\n\n本服务只读取控件树，不执行点击或输入，仅响应 USB 调试连接。");
    }
}
