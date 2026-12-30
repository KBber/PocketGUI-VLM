"""Interactive Windows setup. No network or microphone until explicit start."""
from pathlib import Path
import sys
from uuid import UUID

TARGET = "PocketGUI/Cartesia"


class InvalidSetting(ValueError):
    """Only these validation messages are safe to display."""


def read_credentials():
    import pywintypes
    import win32cred

    try:
        entry = win32cred.CredRead(TARGET, win32cred.CRED_TYPE_GENERIC)
    except pywintypes.error as exc:
        if exc.winerror == 1168:  # ERROR_NOT_FOUND
            return "", ""
        raise RuntimeError("Credential Manager unavailable") from None
    voice = entry["UserName"]
    return entry["CredentialBlob"].decode("utf-16-le"), "" if voice == "PocketGUI" else voice


def save_credentials(key, voice):
    import win32cred

    key, voice = key.strip(), voice.strip()
    if (not key or not key.isascii() or not key.isprintable() or " " in key or len(key) > 1280
            or any(char in key for char in ("'", '"'))):
        raise InvalidSetting("请输入完整的 API Key，不含引号或空格。")
    if voice:
        try:
            voice = str(UUID(voice))
        except ValueError:
            raise InvalidSetting("Voice ID 应为音色的 UUID，暂时不需要播报可留空。") from None
    # pywin32 312 accepts text on write but returns UTF-16LE bytes on read.
    win32cred.CredWrite({
        "TargetName": TARGET, "Type": win32cred.CRED_TYPE_GENERIC,
        "UserName": voice or "PocketGUI", "CredentialBlob": key,
        "Persist": win32cred.CRED_PERSIST_LOCAL_MACHINE,
    })
    if read_credentials() != (key, voice):
        raise RuntimeError("Credential verification failed")


def setup():
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("PocketGUI · Cartesia")
    root.resizable(False, False)
    panel = ttk.Frame(root, padding=22)
    panel.grid()
    ttk.Label(panel, text="语音设置", font=("Microsoft YaHei UI", 15, "bold")).grid(sticky="w")
    status = ttk.Label(panel)
    status.grid(sticky="w", pady=(4, 16))
    ttk.Label(panel, text="Cartesia API Key").grid(sticky="w")
    secret = ttk.Entry(panel, width=54, show="*", exportselection=False)
    secret.grid(sticky="ew", pady=(4, 12))
    ttk.Label(panel, text="Voice ID（可选，中文播报音色）").grid(sticky="w")
    voice = ttk.Entry(panel, width=54)
    voice.grid(sticky="ew", pady=(4, 12))
    speak = tk.BooleanVar()
    ttk.Checkbutton(panel, text="启用语音播报（需 Voice ID，建议佩戴耳机）",
                    variable=speak).grid(sticky="w")
    ttk.Label(panel, text="保存不联网。启动后麦克风音频会发送到 Cartesia 并计费。\n"
                         "只解析指令，不操作手机。回到终端按 Ctrl+C 退出。").grid(sticky="w", pady=14)
    choices = ttk.Frame(panel)
    choices.grid(sticky="e")
    selected = None

    def submit(start):
        nonlocal selected
        try:
            old_key, old_voice = read_credentials()
            key = secret.get().strip() or old_key
            voice_id = voice.get().strip()
            if start and speak.get() and not voice_id:
                raise InvalidSetting("请填写 Voice ID 或取消勾选播报。")
            if not key or (key, voice_id) != (old_key, old_voice):
                save_credentials(key, voice_id)
            secret.delete(0, "end")
        except InvalidSetting as exc:
            messagebox.showerror("请检查配置", str(exc), parent=root)
            return
        except Exception as exc:
            code = getattr(exc, "winerror", None)
            detail = f"Windows 错误 {code}" if isinstance(code, int) else type(exc).__name__
            messagebox.showerror("保存失败", f"无法完成凭据保存和回读（{detail}）。请勿分享密钥。", parent=root)
            return
        status.config(text="已保存到 Windows 凭据管理器。密钥留空即沿用。")
        if start:
            selected = speak.get()
            root.destroy()

    ttk.Button(choices, text="仅保存", command=lambda: submit(False)).pack(side="left", padx=8)
    ttk.Button(choices, text="保存并开启麦克风", command=lambda: submit(True)).pack(side="left")
    try:
        key, voice_id = read_credentials()
        status.config(text="已配置，密钥留空即沿用。" if key else "请粘贴项目密钥，仅保存在当前 Windows 用户下。")
        voice.insert(0, voice_id)
        del key
    except Exception:
        messagebox.showerror("读取失败", "无法访问 Windows 凭据管理器，请检查权限和 pywin32。", parent=root)
        root.destroy()
        return None
    secret.focus_set()
    root.mainloop()
    return selected


def main():
    speak = setup()
    if speak is None:
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import hybrid_agent

    # Fixed options only. Never forward arbitrary launcher args to the device executor.
    sys.argv = ["hybrid_agent.py", "--mic", "--asr-provider", "cartesia"]
    if speak:
        sys.argv.append("--speak")
    print("正在连接 Cartesia，仅解析语音。按 Ctrl+C 退出。", flush=True)
    return hybrid_agent.main()


if __name__ == "__main__":
    raise SystemExit(main())
